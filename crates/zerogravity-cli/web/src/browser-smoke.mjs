// Explicit developer smoke against embedded/attached native binaries and installed
// Firefox. No browser or Node is required by ordinary Rust release builds.
// node src/browser-smoke.mjs /absolute/path/zerogravity --attached-profiles
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtemp, mkdir, readFile, readdir, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { resolve, join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { createInterface } from "node:readline";
import { connect } from "node:net";

const binary = resolve(process.argv[2]);
const root = await mkdtemp(join(tmpdir(), "zg-browser-"));
const residentRoot = process.argv[3] === "--resident" ? resolve(process.argv[4]) : null;
const expected = process.argv[5];
const downloadFixture = process.argv[3] === "--download-fixture";
const attached = process.argv[3] === "--attached-download";
const attachedProfiles = process.argv[3] === "--attached-profiles";
const attachedListeners = process.argv[3] === "--attached-listeners";
const attachedAcquisition = process.argv[3] === "--attached-acquisition";
const attachedTransfers = process.argv[3] === "--attached-transfers";
const externalHost = attached || attachedListeners || attachedAcquisition || attachedTransfers;
const input = externalHost ? createInterface({input:process.stdin, crlfDelay:Infinity}) : null;
const commands = input?.[Symbol.asyncIterator]();
async function readCommand() {
  const row = await commands.next();
  if (row.done) throw new Error("Attached fixture input closed");
  return row.value;
}
const children = [];
let ws;
function child(command, args, env, input = "ignore") {
  const process = spawn(command, args, { cwd: root, env, stdio: [input, "pipe", "pipe"] });
  children.push(process);
  return process;
}
function line(process, pattern) {
  return new Promise((resolve, reject) => {
    let buffers = ["", ""];
    const timeout = setTimeout(() => done(new Error("Process startup timeout")), 20000);
    const exit = () => done(new Error("Process exited before reporting ready"));
    const error = () => done(new Error("Process could not start"));
    const readers = [process.stdout, process.stderr];
    const callbacks = readers.map((reader, index) => data => {
      buffers[index] = (buffers[index] + data.toString()).slice(-16384);
      const match = buffers[index].match(pattern);
      if (match) done(null, match[1]);
    });
    function done(failure, value) {
      clearTimeout(timeout);
      process.off("exit", exit); process.off("error", error);
      readers.forEach((reader,index) => reader.off("data", callbacks[index]));
      // Do not retain or print browser logs containing launch capabilities.
      readers.forEach(reader => reader.resume());
      failure ? reject(failure) : resolve(value);
    }
    readers.forEach((reader,index) => reader.on("data", callbacks[index]));
    process.once("exit", exit); process.once("error", error);
  });
}
async function waitFor(condition, name, timeout = 12000) {
  const end = Date.now() + timeout;
  do {
    if (await condition()) return;
    await delay(100);
  } while (Date.now() < end);
  throw new Error("Browser condition did not settle: " + name);
}
try {
  const env = { ...process.env, HOME: root, XDG_CONFIG_HOME: join(root,"config"), XDG_CACHE_HOME: join(root,"cache") };
  const hostEnv = residentRoot ? {
    ...env, HOME: residentRoot, XDG_CONFIG_HOME: join(residentRoot,"config"), XDG_CACHE_HOME: join(residentRoot,"cache"),
    ZEROGRAVITY_API_KEY: "fixture-inference-only",
  } : env;
  let profileFixture;
  let host;
  if (attachedProfiles) {
    const hostRoot = join(root,"native");
    const clientRoot = join(root,"observer");
    const configuration = join(hostRoot,"config/abird/zerogravity");
    const clientConfiguration = join(clientRoot,"config/abird/zerogravity");
    await mkdir(hostRoot,{mode:0o700});
    await mkdir(clientRoot,{mode:0o700});
    await mkdir(join(configuration,"profiles"),{recursive:true,mode:0o700});
    await mkdir(clientConfiguration,{recursive:true,mode:0o700});
    const original = "# PRIVATE_BROWSER_PROFILE_COMMENT\nschema: zerogravity.pipeline.v2\nrun: {backend: cpu, task: {prompt: PRIVATE_BROWSER_PROFILE_PROMPT, raw: false}}\nui: {theme: light}\n";
    const local = "schema: zerogravity.pipeline.v2\nui: {theme: dark}\n";
    await writeFile(join(configuration,"config.yaml"),original);
    await writeFile(join(clientConfiguration,"config.yaml"),local);
    // Force a second real inventory page without any model/cache fixture.
    for (let index=0; index<34; index++) {
      await writeFile(join(configuration,"profiles",`page-${String(index).padStart(2,"0")}.yaml`),"schema: zerogravity.pipeline.v2\n");
    }
    const scoped = home => ({...env, HOME:home, XDG_CONFIG_HOME:join(home,"config"),
      XDG_CACHE_HOME:join(home,"cache"), XDG_DATA_HOME:join(home,"data"),
      XDG_STATE_HOME:join(home,"state"), XDG_RUNTIME_DIR:home});
    const endpoint = join(hostRoot,"service.sock");
    // An implicit default is a trusted named selection. --config would be portable.
    const daemon = child(binary,["--offline","daemon","--endpoint",endpoint,"--allow","manage_settings,private_details,run"],scoped(hostRoot));
    const serviceId = await line(daemon,/native control ready endpoint=\S+ service_id=(\d+)/);
    host = child(binary,["web","--connect",endpoint,"--listen","127.0.0.1:0"],scoped(clientRoot));
    profileFixture = {daemon,serviceId,endpoint,configuration,clientConfiguration,original,local};
  } else {
    host = externalHost ? null : downloadFixture
      ? child(binary, ["--ignored", "--exact", "pull::monitor::tests::monitor_child", "--nocapture"], {
          ...hostEnv, ZG_MONITOR_FIXTURE:join(root,"cache/abird/zerogravity/models"), ZG_MONITOR_MODE:"web",
        }, "pipe")
      : child(binary, ["--offline", ...(residentRoot ? ["--profile", "local"] : []), "web", "--listen", ":0"], hostEnv);
  }
  const privateUrl = externalHost ? await readCommand() : await line(host, /Web UI: (http:\/\/127\.0\.0\.1:\d+\/ui\/#control=[a-f0-9]{64})/);
  const origin = new URL(privateUrl).origin;
  const profile = join(root,"firefox");
  await mkdir(profile);
  await writeFile(join(profile,"user.js"), [
    'user_pref("browser.shell.checkDefaultBrowser", false);',
    'user_pref("browser.startup.page", 0);',
    'user_pref("browser.newtabpage.enabled", false);',
    'user_pref("app.update.auto", false);',
    'user_pref("datareporting.healthreport.uploadEnabled", false);',
    'user_pref("toolkit.telemetry.enabled", false);',
  ].join("\n"));
  const browser = child(process.env.FIREFOX || "firefox", ["--headless", "--no-remote", "--profile", profile, "--remote-debugging-port", "0", "about:blank"], env);
  const endpoint = await line(browser, /WebDriver BiDi listening on (ws:\/\/127\.0\.0\.1:\d+)/);
  ws = new WebSocket(endpoint + "/session");
  await new Promise((resolve,reject) => {
    const timer = setTimeout(() => reject(new Error("BiDi connection timeout")), 10000);
    ws.addEventListener("open", () => { clearTimeout(timer); resolve(); }, {once:true});
    ws.addEventListener("error", () => { clearTimeout(timer); reject(new Error("BiDi connection failed")); }, {once:true});
  });
  let id = 0;
  const pending = new Map();
  ws.addEventListener("message", event => {
    const message = JSON.parse(event.data);
    const call = pending.get(message.id);
    if (call) {
      pending.delete(message.id);
      clearTimeout(call.timer);
      if (message.type === "error") call.reject(new Error("BiDi " + message.error));
      else call.resolve(message.result);
    }
  });
  function bidi(method, params={}) {
    return new Promise((resolve,reject) => {
      const request = ++id;
      const timer = setTimeout(() => { pending.delete(request); reject(new Error("BiDi timeout: " + method)); }, 15000);
      pending.set(request,{resolve,reject,timer});
      ws.send(JSON.stringify({id:request,method,params}));
    });
  }
  await bidi("session.new",{capabilities:{alwaysMatch:{}}});
  const tree = await bidi("browsingContext.getTree");
  const context = tree.contexts[0].context;
  async function evaluate(expression) {
    const result = await bidi("script.evaluate", {expression, target:{context}, awaitPromise:true});
    if (result.type !== "success") throw new Error("Browser script failed");
    return result.result.value;
  }
  const viewport = (width,height) => bidi("browsingContext.setViewport",{context,viewport:{width,height},devicePixelRatio:1});
  await viewport(1440,900);
  await bidi("browsingContext.navigate",{context,url:privateUrl,wait:"complete"});
  await waitFor(() => evaluate(attachedProfiles || attachedListeners || attachedAcquisition || attachedTransfers
    ? "document.querySelector('.rail-bottom')?.textContent.includes('Attached Service') && document.body.innerText.includes('connected')"
    : "document.body.innerText.includes('Local process') && document.body.innerText.includes('connected')"), "authenticated Home");
  assert.equal(await evaluate("location.hash"), "");
  assert.equal(await evaluate("document.querySelector('h1').textContent"), "Home");
  if (!externalHost && !attachedProfiles) assert.equal(await evaluate("document.body.innerText.includes('offline')"), true);
  if (attachedTransfers) {
    const click = async label => waitFor(() => evaluate("(()=>{const button=Array.from(document.querySelectorAll('button')).find(node=>node.textContent.trim()===" + JSON.stringify(label) + ");if(!button || button.disabled)return false;button.click();return true})()"),"enabled " + label);
    const go = name => evaluate("document.querySelector(" + JSON.stringify('nav button[title="' + name + '"]') + ").click()");
    const key = new URLSearchParams(new URL(privateUrl).hash.slice(1)).get("control");
    const observation = async () => {
      const response=await fetch(origin+"/zg/control/snapshot",{headers:{Authorization:"Bearer "+key}});
      assert.equal(response.status,200);
      return response.json();
    };
    const state = () => evaluate("document.querySelector('.panel-title .state')?.textContent");
    const fact = name => evaluate("Array.from(document.querySelectorAll('.facts dt')).find(node=>node.textContent===" + JSON.stringify(name) + ")?.nextElementSibling.textContent");
    const instrument = () => evaluate("(()=>{window.transferPosts=[];window.transferDisconnected=false;const original=window.fetch;window.fetch=function(resource,options){if(window.transferDisconnected&&String(resource).includes('/zg/control/snapshot'))return Promise.reject(new TypeError('Fixture disconnect'));if(String(resource).includes('/zg/control/actions')&&options?.method==='POST')window.transferPosts.push(JSON.parse(options.body));return original.apply(this,arguments)};return true})()");
    const posts = async () => JSON.parse(await evaluate("JSON.stringify(window.transferPosts)"));
    await go("Downloads");
    await waitFor(async () => await state() === "paused","original attached safe pause");
    const initial=await observation();
    assert.equal(initial.capabilities.download_observation,true);
    assert.equal(initial.capabilities.control_download,true);
    const reference={service_id:initial.download.service_id,operation_id:initial.download.id};
    for (const value of Object.values(reference)) assert.match(value,/^[1-9][0-9]*$/);
    assert.equal(reference.service_id,initial.service_id);
    assert.equal(await fact("Service"),reference.service_id);
    assert.equal(await fact("Operation"),reference.operation_id);
    for (const field of ["total_bytes","total_expected_bytes","total_maximum_bytes","cached_bytes","resumed_bytes","checkpoint_bytes"]) {
      if (initial.download[field] != null) assert.match(initial.download[field],/^(0|[1-9][0-9]*)$/);
    }
    assert.equal((await fact("Accepted")).replace(/[^0-9]/g,""),initial.download.total_bytes);
    await instrument();
    console.log("transfer-browser-ready");
    await click("Resume download");
    await waitFor(async () => await state() === "running" && BigInt((await fact("Accepted")).replace(/[^0-9]/g,"")) > BigInt(initial.download.total_bytes),"original attached accepted prefix");
    await click("Pause download");
    console.log("transfer-browser-pause-requested");
    await waitFor(async () => await state() === "paused" && BigInt((await observation()).download.checkpoint_bytes) > 0n,"original attached pause acknowledgement",30000);
    const paused=await observation();
    assert.equal(paused.download.id,reference.operation_id);
    assert.equal(paused.download.service_id,reference.service_id);
    assert.equal(paused.web_action,initial.web_action,"transfer command replaced original action receipt");
    assert.deepEqual(await posts(),["resume","pause"].map(command=>({kind:"download",...reference,command})));
    assert.equal((await fact("Observed checkpoint")).replace(/[^0-9]/g,""),paused.download.checkpoint_bytes);
    console.log("transfer-browser-paused");
    await bidi("browsingContext.reload",{context,wait:"complete"});
    await waitFor(() => evaluate("document.querySelector('.rail-bottom')?.textContent.includes('Attached Service') && document.querySelector('.header-actions .state')?.textContent.trim()==='connected'"),"attached transfer reload");
    await go("Downloads");
    await waitFor(async () => await state() === "paused","same paused original transfer after reload");
    const reloaded=await observation();
    assert.equal(reloaded.download.id,reference.operation_id);
    assert.equal(reloaded.download.service_id,reference.service_id);
    assert.equal(reloaded.download.checkpoint_bytes,paused.download.checkpoint_bytes,"reload changed the original paused transfer");
    assert.equal(reloaded.web_action,initial.web_action,"reload replayed original work");
    await viewport(390,844);
    await waitFor(() => evaluate("document.documentElement.scrollWidth <= innerWidth + 1"),"attached transfer mobile width");
    await instrument();
    await evaluate("(()=>{window.transferDisconnected=true;document.querySelector('.workspace-title button').click();return true})()");
    await waitFor(() => evaluate("document.querySelector('.header-actions .state')?.textContent.trim()==='disconnected'"),"attached transfer observation disconnect");
    assert.equal(await evaluate("Array.from(document.querySelectorAll('button')).filter(button=>/Pause download|Resume download|Cancel download/.test(button.textContent)).every(button=>button.disabled)"),true,"disconnected transfer offered a command");
    assert.deepEqual(await posts(),[],"disconnect replayed transfer work");
    await evaluate("(()=>{window.transferDisconnected=false;document.querySelector('.workspace-title button').click();return true})()");
    await waitFor(async () => await state() === "paused" && await evaluate("document.querySelector('.header-actions .state')?.textContent.trim()==='connected'"),"same original paused transfer reconnect");
    assert.deepEqual(await posts(),[],"reconnect replayed transfer work");
    assert.equal((await observation()).download.id,reference.operation_id);
    await click("Resume download");
    console.log("transfer-browser-resumed");
    await waitFor(async () => await state() === "durable","same original durable transfer",30000);
    const final=await observation();
    assert.equal(final.download.id,reference.operation_id);
    assert.equal(final.download.service_id,reference.service_id);
    assert.equal(final.download.terminal,true);
    assert.equal(final.web_action,initial.web_action,"resume replaced original acquisition receipt");
    assert.equal(final.runtime.status.loaded_owners,0,"transfer loaded a model");
    assert.equal((await fact("Accepted")).replace(/[^0-9]/g,""),final.download.total_bytes);
    assert.deepEqual(await posts(),[{kind:"download",...reference,command:"resume"}]);
    assert.equal(await evaluate("Array.from(document.querySelectorAll('button')).some(button=>/Pause download|Resume download|Cancel download/.test(button.textContent))"),false,"terminal transfer offered controls");
    await bidi("session.end");
    ws.close();
    assert.equal((await fetch(origin+"/ui/")).status,200,"browser retirement stopped observer");
    assert.equal((await observation()).download.id,reference.operation_id,"browser retirement replaced original transfer");
    console.log("transfer-browser-done");
  } else if (attachedAcquisition) {
    const click = async label => waitFor(() => evaluate("(()=>{const button=Array.from(document.querySelectorAll('button')).find(node=>node.textContent.trim()===" + JSON.stringify(label) + ");if(!button || button.disabled)return false;button.click();return true})()"),"enabled " + label);
    const fill = (selector,value) => evaluate("(()=>{const field=document.querySelector(" + JSON.stringify(selector) + ");if(!field)throw Error('missing field');field.value=" + JSON.stringify(value) + ";field.dispatchEvent(new Event('input',{bubbles:true}));return true})()");
    const go = name => evaluate("document.querySelector(" + JSON.stringify('nav button[title="' + name + '"]') + ").click()");
    const key = new URLSearchParams(new URL(privateUrl).hash.slice(1)).get("control");
    const observation = async () => {
      const response=await fetch(origin+"/zg/control/snapshot",{headers:{Authorization:"Bearer "+key}});
      assert.equal(response.status,200);
      return response.json();
    };
    const latestResult = async () => {
      const snapshot=await observation();
      const response=await fetch(origin+"/zg/control/actions/"+snapshot.web_action,{headers:{Authorization:"Bearer "+key}});
      assert.equal(response.status,200);
      return response.json();
    };
    await evaluate("(()=>{window.acquisitionPosts=[];const original=window.fetch;window.fetch=function(resource,options){if(String(resource).includes('/zg/control/actions')&&options?.method==='POST')window.acquisitionPosts.push(JSON.parse(options.body));return original.apply(this,arguments)};return true})()");
    const posts = async () => JSON.parse(await evaluate("JSON.stringify(window.acquisitionPosts)"));
    const reviewDisabled = () => evaluate("Array.from(document.querySelectorAll('button')).find(button=>button.textContent.trim()==='Review acquisition')?.disabled");
    await go("Models");
    await waitFor(() => evaluate("!!document.querySelector('#acquisition-repository')"),"manual attached acquisition without inventory grants");
    const before=await observation();
    assert.equal(before.capabilities.acquisition,false,"embedded transfer authority leaked");
    assert.equal(before.capabilities.acquisition_preview,true);
    assert.equal(before.capabilities.acquisition_online,true);
    assert.equal(before.capabilities.acquisition_pull,true);
    assert.equal(before.capabilities.acquisition_quant,true);
    const choose = kind => evaluate(`(()=>{const field=document.querySelector('#acquisition-kind');field.value=${JSON.stringify(kind)};field.dispatchEvent(new Event('change',{bubbles:true}));return field.value})()`);
    assert.equal(await choose('quant'),'quant');
    assert.equal(await evaluate("document.querySelector('#acquisition-tag').value"),"","no implicit quant selection");
    await fill("#acquisition-tag","Q4_K_M");
    await fill("#acquisition-repository","fixture/browser");
    await fill("#acquisition-revision","main");
    await evaluate("document.querySelector('#acquisition-offline').click()");
    assert.equal(await reviewDisabled(),true,"floating draft offered acquisition");
    assert.deepEqual(await posts(),[],"draft edits submitted an effect");
    const pin="a".repeat(40);
    const preview = async (files=["LICENSE"]) => {
      await click("Preview acquisition");
      await waitFor(() => evaluate("document.querySelector('[aria-label=\"Acquisition preview\"]')?.textContent.includes(" + JSON.stringify(pin) + ")"),"returned immutable preview");
      const result=await latestResult();
      assert.equal(result.state,"completed");
      assert.equal(result.acquisition.kind,"pull_preview");
      assert.equal(result.acquisition.value.kind,"resolved");
      assert.equal(result.acquisition.value.revision,pin);
      assert.equal(result.acquisition.value.total_bytes,String(3*files.length));
      assert.deepEqual(result.acquisition.value.files,files);
      for (const field of ["service","sequence"]) assert.match(result.acquisition.operation_id[field],/^[1-9][0-9]*$/);
      return result;
    };
    await preview(["LICENSE","config.json","tokenizer.json","vendor:variant-Q4_K_M.gguf"]);
    assert.equal((await posts()).length,1);
    await click("Review acquisition");
    assert.deepEqual(JSON.parse(await evaluate("document.querySelector('[aria-label=\"Confirm attached acquisition\"] pre').textContent")),
      {kind:"quant",provider:"hugging_face",repository:"fixture/browser",revision:pin,tag:"Q4_K_M",subfolder:null});
    await fill("#acquisition-tag","Q8_0");
    await waitFor(() => evaluate("!document.querySelector('[aria-label=\"Confirm attached acquisition\"]')"),"quant edit discards consent");
    assert.equal(await reviewDisabled(),true,"changed quant reused a resolved pin");
    assert.equal(await choose('files'),'files');
    await fill("#acquisition-paths","LICENSE");
    await fill("#acquisition-revision","release");
    await waitFor(() => evaluate("!document.querySelector('[aria-label=\"Acquisition preview\"]')"),"edit invalidates preview");
    assert.equal(await reviewDisabled(),true);
    assert.equal((await posts()).length,1,"edit repeated preview");
    await fill("#acquisition-revision","main");
    await preview();
    await click("Review acquisition");
    await waitFor(() => evaluate("!!document.querySelector('[aria-label=\"Confirm attached acquisition\"]')"),"explicit pinned confirmation");
    const exact={kind:"files",provider:"hugging_face",repository:"fixture/browser",revision:pin,paths:["LICENSE"],subfolder:null};
    assert.deepEqual(JSON.parse(await evaluate("document.querySelector('[aria-label=\"Confirm attached acquisition\"] pre').textContent")),exact);
    await click("Cancel");
    assert.equal((await posts()).length,2,"cancelled consent submitted acquisition");
    await click("Review acquisition");
    await fill("#acquisition-paths","README.md");
    await waitFor(() => evaluate("!document.querySelector('[aria-label=\"Confirm attached acquisition\"]') && !document.querySelector('[aria-label=\"Acquisition preview\"]')"),"draft edit clears exact consent");
    assert.equal(await reviewDisabled(),true,"changed floating draft reused derived pin");
    assert.equal((await posts()).length,2,"confirmation edit submitted an effect");
    await fill("#acquisition-paths","LICENSE");
    await preview();
    await click("Review acquisition");
    await click("Confirm acquisition");
    await waitFor(() => evaluate("!!document.querySelector('[aria-label=\"Acquired source\"]')"),"original native acquisition result");
    const acquired=await latestResult();
    assert.equal(acquired.state,"completed");
    assert.equal(acquired.acquisition.kind,"acquired");
    assert.equal(acquired.acquisition.value.total_bytes,"3");
    assert.equal(acquired.acquisition.value.files,1);
    assert.equal(acquired.acquisition.value.revision,pin);
    assert.equal(await evaluate("document.body.innerText.includes(" + JSON.stringify(acquired.acquisition.value.selector) + ")"),true);
    const sent=await posts();
    assert.equal(sent.length,4);
    assert.deepEqual(sent[3],{kind:"acquire",request:exact,consent:true});
    assert.deepEqual(sent.slice(0,3).map(row=>row.kind),["preview_acquisition","preview_acquisition","preview_acquisition"]);
    const final=await observation();
    assert.equal(final.runtime.status.loaded_owners,0,"acquisition loaded a model");
    assert.equal(await evaluate("Array.from(document.querySelectorAll('button')).some(button=>/Pause download|Resume download/.test(button.textContent))"),false);
    await viewport(390,844);
    await waitFor(() => evaluate("document.documentElement.scrollWidth <= innerWidth + 1"),"attached acquisition mobile width");
    await bidi("browsingContext.reload",{context,wait:"complete"});
    await waitFor(() => evaluate("document.querySelector('h1')?.textContent==='Home' && document.querySelector('.header-actions .state')?.textContent.trim()==='connected' && !!document.querySelector('nav button[title=\"Models\"]')"),"attached acquisition reload");
    await go("Models");
    await waitFor(() => evaluate("!!document.querySelector('#acquisition-repository') && !!document.querySelector('[aria-label=\"Acquired source\"]')"),"retained acquisition after reload");
    assert.equal(await evaluate("document.querySelector('#acquisition-repository').value"),"","reload recreated acquisition draft");
    assert.equal(await evaluate("!!document.querySelector('[aria-label=\"Confirm attached acquisition\"]')"),false,"reload recreated consent");
    assert.equal((await observation()).web_action,final.web_action,"reload repeated accepted work");
    await waitFor(() => evaluate("document.documentElement.scrollWidth <= innerWidth + 1"),"reloaded acquisition mobile width");
    await bidi("session.end");
    ws.close();
    assert.equal((await fetch(origin+"/ui/")).status,200,"browser retirement stopped observer");
    console.log("acquisition-browser-done");
  } else if (attachedListeners) {
    const click = async label => waitFor(() => evaluate("(()=>{const button=Array.from(document.querySelectorAll('button')).find(node=>node.textContent.trim()===" + JSON.stringify(label) + ");if(!button || button.disabled)return false;button.click();return true})()"),"enabled " + label);
    const go = name => evaluate("document.querySelector(" + JSON.stringify('nav button[title="' + name + '"]') + ").click()");
    const key = new URLSearchParams(new URL(privateUrl).hash.slice(1)).get("control");
    const observation = async () => {
      const response = await fetch(origin + "/zg/control/snapshot",{headers:{Authorization:"Bearer " + key}});
      assert.equal(response.status,200);
      return response.json();
    };
    await go("Serve");
    await waitFor(() => evaluate("!!document.querySelector('#listener-owner')"),"attached listener controls");
    assert.equal(await evaluate("document.querySelector('#listener-owner').value"),"");
    assert.equal(await evaluate("Array.from(document.querySelectorAll('button')).find(node=>node.textContent.trim()==='Start inference API').disabled"),true,"listener owner was selected implicitly");
    assert.equal(await evaluate("document.querySelector('#listen-address').value"),"127.0.0.1:0");
    assert.equal(await evaluate("!!document.querySelector('input[type=password]')"),false);
    assert.equal(await evaluate("document.body.innerText.includes('Inference authentication comes from the host')"),true);
    await evaluate("(()=>{const field=document.querySelector('#listener-owner');const option=Array.from(field.options).find(row=>row.textContent.startsWith('listener-model · #'));if(!option)throw Error('missing exact owner');field.value=option.value;field.dispatchEvent(new Event('change',{bubbles:true}));return true})()");
    await click("Start inference API");
    await waitFor(() => evaluate("!!document.querySelector('.endpoint') && document.querySelector('.panel-title .state').textContent==='listening'"),"attached listener started");
    const initial = (await observation()).serving;
    assert.equal(initial.state,"listening");
    for (const name of ["service_id","generation"]) assert.match(initial[name],/^[1-9][0-9]*$/);
    const inference = "http://" + initial.address + "/v1";
    assert.equal((await fetch(inference + "/models")).status,401);
    assert.equal((await fetch(inference + "/models",{headers:{Authorization:"Bearer " + key}})).status,401);
    const headers = {Authorization:"Bearer fixture-inference-key"};
    const response = await fetch(inference + "/models",{headers});
    assert.equal(response.status,200,"host-selected inference authentication failed");
    assert.deepEqual((await response.json()).data.map(model=>model.id),["listener-model"]);
    await bidi("browsingContext.reload",{context,wait:"complete"});
    await waitFor(() => evaluate("document.querySelector('.rail-bottom')?.textContent.includes('Attached Service') && document.body.innerText.includes('connected')"),"attached listener observer reload");
    await go("Serve");
    await waitFor(() => evaluate("!!document.querySelector('.endpoint')"),"retained listener after browser reload");
    assert.deepEqual((await observation()).serving,initial,"browser reload changed the original listener");
    await click("Stop inference API");
    await waitFor(() => evaluate("!!document.querySelector('[aria-label=\"Confirm action\"]')"),"exact listener confirmation");
    const confirmation = await evaluate("document.querySelector('[aria-label=\"Confirm action\"]').textContent");
    assert.ok(confirmation.includes(initial.generation) && confirmation.includes(initial.service_id) && confirmation.includes(initial.address));
    await click("Cancel");
    assert.deepEqual((await observation()).serving,initial,"cancelled confirmation stopped the listener");
    assert.equal((await fetch(inference + "/models",{headers})).status,200);
    await click("Stop inference API");
    await click("Confirm");
    await waitFor(() => evaluate("!!document.querySelector('#listener-owner') && document.body.innerText.includes('Listener stopped; loaded models retained')"),"confirmed native listener stop");
    assert.equal((await observation()).serving.state,"idle");
    await viewport(390,844);
    await waitFor(() => evaluate("document.documentElement.scrollWidth <= innerWidth + 1"),"attached listener mobile width");
    await bidi("session.end");
    ws.close();
    assert.equal((await fetch(origin + "/ui/")).status,200,"browser retirement stopped the Web observer");
    assert.equal((await observation()).serving.state,"idle");
    console.log("listener-browser-done");
  } else if (attachedProfiles) {
    const click = async label => waitFor(() => evaluate("(()=>{const button=Array.from(document.querySelectorAll('button')).find(node=>node.textContent.trim()===" + JSON.stringify(label) + ");if(!button || button.disabled)return false;button.click();return true})()"),"enabled " + label);
    const fill = (selector,value) => evaluate("(()=>{const field=document.querySelector(" + JSON.stringify(selector) + ");if(!field)throw Error('missing field');field.value=" + JSON.stringify(value) + ";field.dispatchEvent(new Event('input',{bubbles:true}));return true})()");
    const go = name => evaluate("document.querySelector(" + JSON.stringify('nav button[title="' + name + '"]') + ").click()");
    const contains = text => evaluate("document.body.innerText.includes(" + JSON.stringify(text) + ")");
    const rowPresent = name => evaluate("Array.from(document.querySelectorAll('.entries .row .row-main')).some(node=>node.textContent===" + JSON.stringify(name) + ")");
    const open = async name => {
      await waitFor(() => rowPresent(name),"profile row " + name);
      await evaluate("Array.from(document.querySelectorAll('.entries .row')).find(button=>button.querySelector('.row-main')?.textContent===" + JSON.stringify(name) + ").click()");
      await waitFor(() => evaluate("document.querySelector('.panel-title h2')?.textContent===" + JSON.stringify(name) + " && !!document.querySelector('#config-search') && document.querySelectorAll('.config-row').length>0"),"observed profile " + name);
    };
    const hostUnchanged = async () => {
      assert.equal(await readFile(join(profileFixture.configuration,"config.yaml"),"utf8"),profileFixture.original);
      assert.equal(await readFile(join(profileFixture.clientConfiguration,"config.yaml"),"utf8"),profileFixture.local);
      assert.deepEqual(await readdir(profileFixture.clientConfiguration),["config.yaml"]);
      assert.equal(await evaluate("document.querySelector('.theme-control').textContent.includes('Light') && document.querySelector('.shell').classList.contains('light')"),true,"inactive profile changed selected host appearance");
      assert.equal(await contains("PRIVATE_BROWSER_PROFILE"),false,"private configuration reached rendered browser content");
    };
    const noActivationOrRaw = async () => {
      assert.equal(await evaluate("Array.from(document.querySelectorAll('button')).some(button=>['Activate profile','Edit YAML'].includes(button.textContent.trim()))"),false);
    };
    await go("Profiles");
    await waitFor(() => rowPresent("default"),"attached profile inventory");
    assert.equal(await evaluate("document.querySelectorAll('.entries .row').length"),32);
    await click("Next profiles");
    await waitFor(() => rowPresent("page-33"),"second native profile page");
    assert.equal(await rowPresent("default"),false);
    await click("First profiles");
    await waitFor(() => rowPresent("default"),"first native profile page");
    await open("default");
    await waitFor(() => evaluate("document.querySelector('.theme-control').textContent.includes('Light') && document.querySelector('.shell').classList.contains('light')"),"selected host light appearance");
    await noActivationOrRaw();
    await hostUnchanged();
    await go("Profiles");
    await waitFor(() => rowPresent("default"),"return to profile inventory");
    await fill("#profile-name","browserdesk");
    await click("Create profile");
    await waitFor(() => rowPresent("browserdesk"),"rendered created host profile");
    await open("browserdesk");
    await waitFor(() => contains("Editing a host profile"),"inactive host profile selection");
    // Even with an explicit run grant, an empty host has no eligible run target.
    await waitFor(() => evaluate("document.querySelector('#profile-run-owner')?.options.length === 1 && Array.from(document.querySelectorAll('button')).some(b => b.textContent === 'Run once with profile' && b.disabled)"),"no implicit model for a profile run");
    await noActivationOrRaw();
    await hostUnchanged();
    await fill("#config-search","ui.theme");
    await click("Edit");
    await waitFor(() => evaluate("document.querySelector('#config-draft')?.tagName==='SELECT'"),"inactive theme draft");
    await evaluate("(()=>{const field=document.querySelector('#config-draft');field.value='dark';field.dispatchEvent(new Event('change',{bubbles:true}));return true})()");
    await hostUnchanged();
    await click("Save configuration");
    await waitFor(() => evaluate("!document.querySelector('#config-draft') && document.querySelector('.config-row > .mono')?.textContent.trim()==='dark'"),"saved inactive dark theme");
    await waitFor(() => contains("Saved host profile"),"retained native profile save outcome");
    assert.match(await readFile(join(profileFixture.configuration,"profiles/browserdesk.yaml"),"utf8"),/theme: dark/);
    await hostUnchanged();
    await click("Validate");
    await waitFor(() => contains("Valid configuration (cold policy only)"),"rendered native validation outcome");
    await fill("#copy-profile","browsercopy");
    await click("Copy profile");
    await waitFor(() => contains("Copied host profile"),"retained native copy outcome");
    assert.match(await readFile(join(profileFixture.configuration,"profiles/browsercopy.yaml"),"utf8"),/theme: dark/);
    await hostUnchanged();
    await go("Profiles");
    await open("browsercopy");
    await waitFor(() => contains("Editing a host profile"),"copied inactive selection");
    await noActivationOrRaw();
    await hostUnchanged();
    await click("Remove profile");
    await waitFor(() => evaluate("!!document.querySelector('[aria-label=\"Confirm action\"]')"),"rendered remove confirmation");
    await click("Cancel");
    assert.equal(await evaluate("!!document.querySelector('[aria-label=\"Confirm action\"]')"),false);
    assert.equal((await stat(join(profileFixture.configuration,"profiles/browsercopy.yaml"))).isFile(),true);
    await click("Remove profile");
    await click("Confirm");
    await waitFor(() => contains("Removed host profile"),"rendered native remove outcome");
    await assert.rejects(stat(join(profileFixture.configuration,"profiles/browsercopy.yaml")),{code:"ENOENT"});
    await go("Profiles");
    await waitFor(async () => await rowPresent("browserdesk") && !await rowPresent("browsercopy"),"removed profile inventory");
    await hostUnchanged();
    await bidi("browsingContext.reload",{context,wait:"complete"});
    await waitFor(() => evaluate("document.querySelector('.rail-bottom')?.textContent.includes('Attached Service') && document.body.innerText.includes('connected')"),"attached observer reload");
    await go("Profiles");
    await waitFor(async () => await rowPresent("browserdesk") && !await rowPresent("browsercopy"),"authoritative inventory after browser reload");
    await bidi("session.end");
    ws.close();
    assert.equal((await fetch(origin + "/ui/")).status,200,"browser retirement closed the Web observer");
    async function stop(process,name) {
      const exited = new Promise(resolve => process.once("exit",resolve));
      process.kill("SIGTERM");
      await Promise.race([exited,delay(15000,undefined,{ref:false})]);
      assert.equal(process.exitCode,0,name + " did not join cleanly");
    }
    await stop(host,"attached Web observer");
    assert.equal(profileFixture.daemon.exitCode,null,"Web retirement stopped the original Service");
    const info = await new Promise((resolve,reject) => {
      const socket = connect({path:profileFixture.endpoint});
      let response = "";
      socket.setTimeout(5000,() => socket.destroy(new Error("Native observation timeout")));
      socket.once("error",reject);
      socket.once("connect",() => socket.write("GET /zg/v1/info HTTP/1.1\r\nHost: zerogravity.local\r\nConnection: close\r\n\r\n"));
      socket.on("data",chunk => {
        response += chunk.toString();
        if (response.length > 65536) socket.destroy(new Error("Native observation exceeded bound"));
      });
      socket.once("end",() => {
        try {
          assert.match(response,/^HTTP\/1\.1 200 /);
          resolve(JSON.parse(response.slice(response.indexOf("\r\n\r\n")+4)));
        } catch (error) { reject(error); }
      });
    });
    assert.equal(String(info.service_id),profileFixture.serviceId,"original native identity changed after Web retirement");
    await stop(profileFixture.daemon,"native profile Service");
    await assert.rejects(stat(profileFixture.endpoint),{code:"ENOENT"});
    console.log("Attached profile browser: real paged inventory, create/open, inactive theme draft/save, native validate/copy, absent activation/raw, remove cancel/confirm, reload and independent observer retirement");
  } else if (attached) {
    const go = name => evaluate("document.querySelector(" + JSON.stringify('nav button[title="' + name + '"]') + ").click()");
    const state = () => evaluate("document.querySelector('.panel-title .state')?.textContent");
    const operation = () => evaluate("Array.from(document.querySelectorAll('.facts dt')).find(node=>node.textContent==='Operation')?.nextElementSibling.textContent");
    const fact = name => evaluate("Array.from(document.querySelectorAll('.facts dt')).find(node=>node.textContent===" + JSON.stringify(name) + ")?.nextElementSibling.textContent");
    await go("Downloads");
    await waitFor(async () => await state() === "paused", "attached initial safe pause");
    const identity = await operation();
    assert.match(identity, /^[1-9][0-9]*$/);
    console.log("Attached browser ready");
    assert.equal(await readCommand(), "native-paused");
    // The native client has resumed and paused after accepting a prefix.
    // Require the observed checkpoint, not just the old paused label.
    await waitFor(async () => await state() === "paused" && (await fact("Observed checkpoint")) !== "0 B" &&
      await evaluate("document.querySelector('progress')?.value > 0"), "native pause in attached browser");
    assert.equal(await operation(), identity);
    const cancel = process.argv[4] === "cancelled";
    const label = cancel ? "Cancel download" : "Resume download";
    await waitFor(() => evaluate("(()=>{const b=Array.from(document.querySelectorAll('button')).find(b=>b.textContent.trim()===" + JSON.stringify(label) + ");if(!b || b.disabled)return false;b.click();return true})()"), "attached exact operation command");
    await waitFor(async () => await state() === (cancel ? "cancelled" : "durable"), "attached terminal transfer outcome");
    assert.equal(await operation(), identity);
    console.log("Attached browser terminal");
    // Browser retirement must leave the foreground TUI and its host alive.
    await bidi("session.end");
    ws.close();
    assert.equal((await fetch(origin + "/ui/")).status, 200);
    console.log("Attached browser: native safe pause, browser exact-operation " + (cancel ? "cancel" : "resume") + ", same terminal identity and independent browser retirement");
  } else {
  for (const [width,height] of [[1440,900],[900,700],[390,844]]) {
    await viewport(width,height);
    await waitFor(() => evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), "responsive width " + width);
  }
  await evaluate("document.querySelector('[aria-label=\"Toggle navigation\"]').click()");
  await evaluate("document.querySelector('nav button[title=\"Running\"]').click()");
  assert.equal(await evaluate("document.querySelector('h1').textContent"), "Running");
  assert.equal(await evaluate("document.body.innerText.includes('No model owners')"), true);
  await evaluate("document.dispatchEvent(new KeyboardEvent('keydown',{key:'F1',bubbles:true}))");
  await waitFor(() => evaluate("!!document.querySelector('[role=dialog]')"), "palette");
  await evaluate("(()=>{let input=document.querySelector('[aria-label=\"Search views\"]');input.value='serve';input.dispatchEvent(new Event('input',{bubbles:true}));input.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));return true})()");
  assert.equal(await evaluate("document.querySelector('h1').textContent"), "Serve");
  assert.equal(await evaluate("!!document.querySelector('[role=dialog]')"), false);
  await viewport(1440,900);
  assert.equal(await evaluate("document.querySelector('h1').textContent"), "Serve");
  await bidi("browsingContext.reload",{context,wait:"complete"});
  await waitFor(() => evaluate("document.body.innerText.includes('Local process') && document.body.innerText.includes('connected')"), "tab-local reload");
  await evaluate("Array.from(document.querySelectorAll('footer button')).find(button=>button.textContent==='Lock').click()");
  await waitFor(() => evaluate("document.body.innerText.includes('Unlock local control')"), "lock");
  assert.equal(await evaluate("sessionStorage.getItem('zg-control-session') === null"), true);
  await bidi("browsingContext.navigate",{context,url:privateUrl,wait:"complete"});
  await waitFor(() => evaluate("document.body.innerText.includes('Local process')"), "reopen private URL");
  const click = async label => {
    const expression = "(()=>{const b=Array.from(document.querySelectorAll('button')).find(b=>b.textContent.trim()===" + JSON.stringify(label) + ");if(!b || b.disabled)return false;b.click();return true})()";
    await waitFor(() => evaluate(expression), "enabled " + label, 90000);
  };
  const fill = (selector, value) => evaluate("(()=>{const field=document.querySelector(" + JSON.stringify(selector) + ");field.value=" + JSON.stringify(value) + ";field.dispatchEvent(new Event('input',{bubbles:true}));return true})()");
  const go = name => evaluate("document.querySelector(" + JSON.stringify('nav button[title="' + name + '"]') + ").click()");
  const contains = text => evaluate("document.body.innerText.includes(" + JSON.stringify(text) + ")");
  await fill("#quick-source", "/tmp/invalid-browser-model.gguf");
  await click("Load model");
  await waitFor(() => contains("The control action or input was refused"), "typed POST rejection");
  await go("Models");
  await waitFor(async () => await contains("Model inventory") && await contains("Local") && !await contains("Waiting for cold model inventory"), "cold model shelf");
  await click("Discover");
  await waitFor(() => contains("Hugging Face"), "source inventory");
  await evaluate("Array.from(document.querySelectorAll('button.row')).find(b=>b.textContent.includes('Hugging Face')).click()");
  await waitFor(() => contains("Qwen/Qwen3.5-0.8B"), "curated repository inventory");
  await fill('[aria-label="Repository query"]', "qwen3.5-0.8b");
  await waitFor(async () => await contains("Qwen/Qwen3.5-0.8B") && !await contains("Qwen/Qwen3.5-2B"), "curated repository search");
  await click("Manage sources");
  await fill("#discovery-name", "qwen-fixture");
  await fill("#discovery-scope", "Qwen");
  await click("Add source");
  await waitFor(() => evaluate("Array.from(document.querySelectorAll('button.row')).some(b=>b.textContent.includes('qwen-fixture'))"), "persisted source addition");
  await click("Manage sources");
  await evaluate("Array.from(document.querySelectorAll('.form-actions')).find(r=>r.textContent.includes('qwen-fixture') && r.querySelector('button')).querySelector('button:last-child').click()");
  await waitFor(() => evaluate("!Array.from(document.querySelectorAll('button.row')).some(b=>b.textContent.includes('qwen-fixture'))"), "persisted source removal");
  await viewport(390,844);
  await waitFor(() => evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), "catalog responsive width");
  await viewport(1440,900);
  await click("Transfers");
  await waitFor(() => contains("No matching observations."), "partial shelf");
  await go("Devices");
  await waitFor(async () => await contains("cpu:0") && await contains("Physical inventory"), "physical owner inventory");
  await go("Downloads");
  if (downloadFixture) {
    await waitFor(() => evaluate("document.querySelector('.panel-title .state')?.textContent==='paused'"), "original safe pause");
    await click("Resume download");
    await waitFor(() => evaluate("document.querySelector('progress')?.value > 0"), "accepted transfer prefix");
    await click("Pause download");
    await waitFor(() => evaluate("document.querySelector('.panel-title .state')?.textContent==='paused'"), "range checkpoint");
    await click("Resume download");
    await waitFor(() => evaluate("document.querySelector('.panel-title .state')?.textContent==='durable'"), "durable original publication");
    await go("Models");
    await waitFor(() => contains("fixture/monitor"), "published cache observation");
    console.log("Browser download: original operation pause, exact-range resume, durable publication and cold cache observation");
  } else {
    await waitFor(async () => await contains("No download operation") || await contains("Acquisition is not compiled"), "empty transfer");
  }
  await go("Models");
  if (await evaluate("!!document.querySelector('#pull-source')")) {
    await fill("#pull-source", "hf:fixture/model@" + "1".repeat(40));
    await fill("#pull-selection", "model.gguf");
    await click("Preview pull");
    await waitFor(async () => await contains("1 exact files") && await contains("model.gguf"), "pinned acquisition preview");
    await waitFor(() => evaluate("Array.from(document.querySelectorAll('button')).some(b=>b.textContent.trim()==='Confirm pull' && b.disabled)"), "offline consent refusal");
    await fill("#pull-selection", "quant:Q4_K_M");
    await waitFor(() => evaluate(`!document.querySelector('[aria-label="Confirm acquisition"]')`), "changed draft invalidates consent");
    await click("Preview pull");
    await waitFor(() => contains("GGUF quant: Q4_K_M"), "exact quant preview");
  }
  if (residentRoot) {
    await click("Local");
    await waitFor(() => contains("fixture/serve"), "original cached snapshot shelf");
    await click("Inspect");
    await waitFor(() => contains("Manifest identity checked"), "exact digest inspection");
    await click("Verify payloads");
    await waitFor(() => contains("Payloads verified"), "original digest verification", 90000);
    await fill("#cache-alias", "web-fixture");
    await click("Create alias");
    await waitFor(() => contains("by-name:web-fixture"), "non-replacing alias");
    await click("Preview removal");
    await waitFor(() => contains("Removal preview; no mutation"), "removal preview");
    await click("Remove snapshot");
    await click("Cancel");
    assert.equal(await contains("fixture/serve"), true);
    await waitFor(() => evaluate("!!document.querySelector('#model-execution') && document.querySelector('#model-execution').options.length>1"), "model execution choices");
    assert.equal(await evaluate("document.querySelector('#model-execution').value"), "null");
    await evaluate(`(() => { const select=document.querySelector("#model-execution"); const cpu=Array.from(select.options).find(o=>!o.disabled && o.textContent==="CPU"); if(!cpu) throw Error("missing CPU choice"); select.value=cpu.value; select.dispatchEvent(new Event("change",{bubbles:true})); })()`);
    assert.equal(await evaluate("JSON.parse(document.querySelector('#model-execution').value).backend"), "cpu");
    await click("Load");
    await waitFor(() => contains("Model route set loaded"), "explicit CPU load from Models", 90000);
    await go("Running");
    await click("Unload owner");
    await click("Confirm");
    await waitFor(() => contains("No model owners"), "device-selected owner retired", 90000);
    console.log("Browser library: cached/catalog/partial shelves, exact inspect/verify/alias/removal preview, offline consent, model-local execution choice and load");
  }
  if (!residentRoot && !downloadFixture) {
    await go("Profiles");
    await waitFor(() => contains("config.yaml"), "profile inventory").catch(async error => { console.error(await evaluate("document.querySelector('main').innerText")); throw error; });
    await fill("#profile-name", "browserdesk");
    await click("Create profile");
    await waitFor(() => evaluate("Array.from(document.querySelectorAll('.entries .row')).some(b=>b.textContent.includes('browserdesk'))"), "created profile observation");
    await evaluate("Array.from(document.querySelectorAll('.entries .row')).find(b=>b.textContent.includes('browserdesk')).click()");
    await waitFor(() => contains("run.backend"), "typed config observation");
    await fill("#config-search", "run.backend");
    await click("Edit");
    await fill("#config-draft", "cpu");
    await click("Save configuration");
    await waitFor(() => contains("Saved configuration"), "typed save");
    await waitFor(() => evaluate("!document.querySelector('#config-draft') && document.querySelector('.config-row > .mono')?.textContent.trim() === 'cpu'"), "saved observation");
    await click("Edit YAML");
    await fill("#config-draft", "schema: zerogravity.pipeline.v2\nrun: {backend: cpu, task: {raw: true}}\n");
    await click("Save configuration");
    await waitFor(() => evaluate("!document.querySelector('#config-draft')"), "raw save").catch(async error => { console.error(await evaluate("document.querySelector('main').innerText")); throw error; });
    await click("Validate");
    await waitFor(() => contains("Valid configuration"), "validate");
    await click("Activate profile");
    await waitFor(() => evaluate("document.querySelector('.profile').textContent.includes('browserdesk')"), "active profile");
    await click("Theme: Auto");
    await waitFor(() => evaluate("document.querySelector('#config-search')?.value === 'ui.theme' && document.querySelector('.config-row')?.innerText.includes('ui.theme')"), "appearance shortcut");
    await click("Edit");
    await waitFor(() => evaluate("document.querySelector('#config-draft')?.tagName === 'SELECT'"), "typed theme picker");
    await evaluate("(()=>{const e=document.querySelector('#config-draft'); e.value='light'; e.dispatchEvent(new Event('change',{bubbles:true}));})()");
    await waitFor(() => evaluate("document.querySelector('.shell').classList.contains('light')"), "theme preview");
    await click("Cancel draft");
    await waitFor(() => evaluate("document.querySelector('.theme-control').textContent.includes('Auto')"), "cancel preview");
    await click("Edit");
    await evaluate("(()=>{const e=document.querySelector('#config-draft'); e.value='dark'; e.dispatchEvent(new Event('change',{bubbles:true}));})()");
    await click("Save configuration");
    await waitFor(() => evaluate("!document.querySelector('#config-draft') && document.querySelector('.config-row > .mono')?.textContent.trim() === 'dark' && !document.querySelector('.shell').classList.contains('light')"), "persisted dark theme");
    await go("Home");
    await waitFor(() => evaluate("document.querySelector('.theme-control').textContent.includes('Dark')"), "active theme after navigation");
    await click("Theme: Dark");
    await waitFor(() => evaluate("document.querySelector('#config-search')?.value === 'ui.theme' && document.querySelector('.config-row')?.innerText.includes('ui.theme')"), "reopen appearance");

    await fill("#copy-profile", "browsercopy");
    await click("Copy profile");
    await waitFor(() => contains("Created profile browsercopy"), "copy");
    await go("Profiles");
    await waitFor(() => evaluate("Array.from(document.querySelectorAll('.entries .row')).some(b=>b.textContent.includes('browsercopy'))"), "copied profile observation");
    await evaluate("Array.from(document.querySelectorAll('.entries .row')).find(b=>b.textContent.includes('browsercopy')).click()");
    await waitFor(() => contains("Editing only; not active"), "inactive copy");
    await click("Remove profile");
    await click("Cancel");
    await click("Remove profile");
    await click("Confirm");
    await waitFor(() => contains("Removed profile"), "remove");
    await go("Logs");
    await waitFor(() => contains("Save config completed"), "shared log ring");
    await click("Pause logs");
    await waitFor(() => contains("Paused view; collection continues"), "log pause");
    await fill('[aria-label="Search logs"]', "Save config");
    await waitFor(() => evaluate("Array.from(document.querySelectorAll('.log-row')).every(row=>row.textContent.includes('Save config')) && document.querySelectorAll('.log-row').length>0"), "log filter");
    await click("Follow logs");
    await viewport(390,844);
    await waitFor(() => evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), "logs responsive width");
    await viewport(1440,900);
    console.log("Browser settings: profile create/copy/activate/remove, typed and raw save, validation, bounded log search and pause/follow");
  }
  await go("Home");
  if (residentRoot) {
    // Real action buttons, original cached fixture, actual inference output.
    // Wait for the authoritative empty route phase after retirement.
    // No test transport or injected frontend state.
    await waitFor(() => evaluate("!!document.querySelector('#quick-source')"), "empty route phase");
    await fill("#quick-source", "");
    await click("Load model");
    await waitFor(() => contains("Model route set loaded"), "model load", 90000);
    await waitFor(() => evaluate("!!document.querySelector('#quick-owner')"), "ready owner", 90000);
    await fill("#quick-prompt", "Continue: 1, 2, 3,");
    assert.equal(await evaluate("document.querySelector('.check input').checked"), false);
    await click("Run");
    await waitFor(() => evaluate("!!document.querySelector('.response-text')"), "streamed response", 90000);
    await waitFor(() => evaluate("document.querySelector('.response-text')?.textContent===" + JSON.stringify(expected)), "exact original output", 90000);
    await waitFor(() => evaluate("!!document.querySelector('.action-message') && document.querySelector('.action-message').textContent.includes('output tokens')"), "original terminal usage", 90000);
    await go("Serve");
    await fill("#listen-address", "127.0.0.1:0");
    await click("Start inference API");
    await waitFor(() => evaluate("!!document.querySelector('.endpoint') && document.querySelector('.endpoint').textContent.endsWith('/v1')"), "listener started", 90000);
    const inference = await evaluate("document.querySelector('.endpoint').textContent.trim()");
    const rejected = await fetch(inference + "/models");
    assert.equal(rejected.status, 401);
    const controlKey = new URLSearchParams(new URL(privateUrl).hash.slice(1)).get("control");
    const wrongAuthority = await fetch(inference + "/models", {headers:{Authorization:"Bearer " + controlKey}});
    assert.equal(wrongAuthority.status, 401);
    const models = await fetch(inference + "/models", {headers:{Authorization:"Bearer fixture-inference-only"}});
    assert.equal(models.status, 200);
    assert.deepEqual((await models.json()).data.map(model=>model.id), ["configured"]);
    await click("Stop inference API");
    await click("Confirm");
    await waitFor(() => contains("Listener stopped; loaded models retained"), "listener stopped", 90000);
    await go("Running");
    await waitFor(() => evaluate("!!document.querySelector('#owner-prompt')"), "running owner");
    await waitFor(() => evaluate("!!document.querySelector('.model-performance') && document.querySelector('.model-performance').textContent.includes('Avg TTFT') && !document.querySelector('.metric-number').textContent.includes('—')"), "observed performance");
    assert.equal(await evaluate("document.querySelector('.layer-map').textContent.includes('Host CPU')"), true);
    assert.equal(await evaluate("document.querySelectorAll('.layer-track > div').length"), 24);
    assert.equal(await evaluate("document.querySelector('.layer-track > div').title"), "Layers 0 · Host CPU");
    assert.equal(await evaluate("document.querySelector('.layer-track > div:last-child').title"), "Layers 23 · Host CPU");
    await evaluate("document.querySelector('.performance-details > summary').click()");
    assert.equal(await evaluate("document.querySelector('.performance-details').open"), true);
    assert.equal(await evaluate("document.querySelector('.performance-details').textContent.includes('First-token samples')"), true);
    await click("Unload owner");
    await click("Cancel");
    assert.equal(await evaluate("!!document.querySelector('#owner-prompt')"), true);
    await click("Unload owner");
    await click("Confirm");
    await waitFor(() => contains("No model owners"), "owner retired", 90000);
    await go("Home");
    await waitFor(() => evaluate("!!document.querySelector('#quick-source')"), "empty runtime");
    await fill("#quick-prompt", "Continue: 1, 2, 3,");
    await click("Load and run");
    await waitFor(() => evaluate("document.querySelector('.response-text')?.textContent===" + JSON.stringify(expected)), "combined load and run", 90000);
    await waitFor(() => evaluate("!!document.querySelector('.action-message') && document.querySelector('.action-message').textContent.includes('output tokens')"), "combined terminal usage", 90000);
    await bidi("browsingContext.reload",{context,wait:"complete"});
    await waitFor(() => evaluate("document.querySelector('.response-text')?.textContent===" + JSON.stringify(expected)), "retained exact Web receipt after reload", 90000);
    console.log("Browser resident: actual cached load/invoke, original output and usage, authenticated inference start/stop, confirmed unload, combined load/run and retained receipt");
  }
  // Optional local screenshot for visual review, never a credential or
  // arbitrary browser-history capture. No artifact is required for the test.
  if (process.env.ZG_WEB_SCREENSHOT) {
    const image = await bidi("browsingContext.captureScreenshot",{context});
    await writeFile(process.env.ZG_WEB_SCREENSHOT,Buffer.from(image.data,"base64"));
  }
  await bidi("session.end");
  ws.close();
  assert.equal((await fetch(origin + "/ui/")).status, 200);
  if (downloadFixture) host.stdin.end("done\n");
  else host.kill("SIGTERM");
  await Promise.race([new Promise(resolve => host.once("exit",resolve)), delay(15000,undefined,{ref:false})]);
  assert.equal(host.exitCode, 0, "foreground host did not retire successfully");
  console.log("Embedded browser: authenticated Home, desktop/tablet/mobile, navigation/palette, reload/lock, browser retirement independent of host");
  }
} finally {
  input?.close();
  ws?.close();
  for (const process of children.reverse()) {
    if (process.exitCode === null && process.signalCode === null) {
      process.kill("SIGTERM");
      await Promise.race([new Promise(resolve => process.once("exit",resolve)), delay(5000)]);
      if (process.exitCode === null && process.signalCode === null) {
        process.kill("SIGKILL");
        await new Promise(resolve => process.once("exit",resolve));
      }
    }
  }
  await rm(root,{recursive:true,force:true});
}
