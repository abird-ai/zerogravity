// Model/cache/device presentation over original, separately observed owners.
// Selection and drafts are client-local; all effects use the shared slot.
import { createEffect, createMemo, createSignal, on, For, Show, Switch, Match } from "solid-js";
import { ConfirmButton, PromptField } from "./resident.jsx";
import { AttachedAcquisition } from "./acquisition.jsx";

const digestValid = value => /^[0-9a-f]{64}$/.test(value);
const aliasValid = value => /^[a-z0-9](?:[a-z0-9.-]{0,238}[a-z0-9])?$/.test(value);
const textBytes = value => new TextEncoder().encode(value).length;
const amount = value => value == null ? "Unknown" : value.toLocaleString() + " bytes";
const repositoryAmount = value => value == null ? "Unknown" : BigInt(value).toLocaleString() + " bytes";
function Facts(props) {
  return <dl class="facts"><For each={props.items}>{([name, value]) => <><dt>{name}</dt><dd>{value}</dd></>}</For></dl>;
}
function InventoryNotice(props) {
  return <>
    <Show when={props.inventory.state() === "loading"}><p class="subtle inventory-notice" role="status">Refreshing owner observations…</p></Show>
    <Show when={props.inventory.notice()}><p class="notice" role="alert">{props.inventory.notice()} — refresh to observe again.</p></Show>
  </>;
}
function CachedActions(props) {
  const [alias, setAlias] = createSignal("");
  const [previewReceipt, setPreviewReceipt] = createSignal(null);
  const [execution, setExecution] = createSignal(null);
  const choiceKey = choice => JSON.stringify(choice.execution);
  const choices = createMemo(() => {
    const rows = props.executionChoices ?? [{label:"Automatic",execution:null}];
    const selected = execution();
    const inheritedAuto = selected?.execution?.backend === "auto" && !selected.execution.device && props.value.execution_default === "Auto";
    return selected && !inheritedAuto && !rows.some(row => choiceKey(row) === choiceKey(selected))
      ? [...rows, {...selected,refusal:"Not currently observed"}] : rows;
  });
  const current = () => {
    const selected = execution();
    return selected?.execution?.backend === "auto" && !selected.execution.device && props.value.execution_default === "Auto"
      ? "null" : selected ? choiceKey(selected) : "null";
  };
  const placement = () => execution()?.execution ? {execution:execution().execution} : {};
  const ready = () => props.ready && props.work.ready();
  const empty = () => props.value.runtime.status.phase === "empty";
  const runnable = () => empty() && !props.refusal;
  const digest = () => props.digest;
  const source = () => "sha256:" + digest();
  const request = kind => ({kind, digest:digest()});
  const available = kind => !props.value.attached || props.value.capabilities.cache_actions?.[kind] === true;
  createEffect(() => { void props.digest; void props.observation; setPreviewReceipt(null); });
  const preview = () => {
    const receipt = previewReceipt();
    const result = props.work.result();
    return receipt && receipt.digest === digest() && result?.id === receipt.id && result.state === "completed" && !result.cancel_requested &&
      (!props.value.attached || (result.cache?.kind === "reclaimed" && result.cache.status === "dry_run" && result.cache.report?.snapshot === digest()));
  };
  return <>
    <Show when={!props.value.attached}>
    <div class="execution-field">
      <label for="model-execution">Execution</label>
      <select id="model-execution" disabled={!ready() || !runnable()} value={current()} onChange={event => {
        const choice = choices().find(row => choiceKey(row) === event.currentTarget.value);
        if (choice && !choice.refusal) setExecution(choice.execution === null ? null : choice);
      }}>
        <For each={choices()}>{choice => <option value={choiceKey(choice)} disabled={!!choice.refusal}>{choice.label}{choice.refusal ? " · " + choice.refusal : ""}</option>}</For>
      </select>
    </div>
    </Show>
    <Show when={props.value.attached}><p class="field-hint">Host policy selects execution. The original loader revalidates source and admission when loading.</p></Show>
    <div class="form-actions">
      <Show when={available("inspect")}><button disabled={!ready()} onClick={() => props.work.dispatch(request("inspect"))}>Inspect</button></Show>
      <Show when={available("verify")}><button disabled={!ready()} onClick={() => props.work.dispatch(request("verify"))}>Verify payloads</button></Show>
      <button disabled={!ready() || !runnable() || props.value.capabilities.load === false} onClick={() => props.work.dispatch({kind:"load",source:source(),...placement()})}>Load</button>
      <Show when={!props.value.attached}>
      <button disabled={!ready() || !runnable() || !props.value.capabilities.serve} onClick={async () => {
        const receipt = await props.work.dispatch({kind:"load",source:source(),...placement()});
        if (receipt) props.navigate("Serve");
      }}>Load for serving</button>
      </Show>
    </div>
    <Show when={props.refusal}><p class="notice">{props.refusal}</p></Show>
    <Show when={!empty()}><p class="field-hint">Retire the current route set or invoke its exact owner from Running.</p></Show>
    <PromptField id="cached-prompt" work={props.work} defaultChat={props.value.configuration.chat} label="Load and run" disabled={!props.ready || !runnable() || props.value.capabilities.load === false || props.value.capabilities.invoke === false} submit={(prompt,chat) => props.work.dispatch({kind:"run_source",source:source(),prompt,chat,...placement()})}/>
    <Show when={available("alias")}>
    <label class="field-label" for="cache-alias">Add a by-name alias</label>
    <input id="cache-alias" placeholder="my-model" value={alias()} onInput={event => setAlias(event.currentTarget.value)}/>
    <div class="form-actions">
      <button disabled={!ready() || !aliasValid(alias())} onClick={() => props.work.dispatch({...request("alias"),name:alias()})}>Create alias</button>
      <span class="subtle">Existing aliases are never retargeted.</span>
    </div>
    </Show>
    <Show when={available("reclaim")}>
    <div class="form-actions">
      <button disabled={!ready()} onClick={async () => {
        setPreviewReceipt(null);
        const target = digest();
        const receipt = await props.work.dispatch({kind:"removal_preview",digest:target});
        if (receipt) setPreviewReceipt({id:receipt.id,digest:target});
      }}>Preview removal</button>
    </div>
    <Show when={preview()}>
      <p class="field-hint">Preview completed. Removal must revalidate this exact digest and its original cache readers/references.</p>
      <ConfirmButton work={props.work} disabled={!props.ready || !preview()} request={() => ({...request("remove"),confirm:true})}
        label={"Remove exact cached snapshot sha256:" + digest() + "? Active readers and references refuse removal. No references are deleted."}>Remove snapshot</ConfirmButton>
    </Show>
    </Show>
  </>;
}
function PullForm(props) {
  const [selection, setSelection] = createSignal("");
  const [preview, setPreview] = createSignal(null);
  const [source, setSource] = props.source;
  // An explicitly chosen catalog recipe fills only the draft.
  createEffect(() => {
    props.recipeRevision();
    setSelection(props.selectionDraft?.() ?? "");
    setPreview(null);
  });
  const ready = () => props.work.ready() && !props.value.configuration.offline;
  const valid = () => !!source().trim() && textBytes(source()) <= 4096 && textBytes(selection()) <= 65536;
  const matching = () => preview() && props.work.result()?.id === preview().id && props.work.result()?.state === "completed" && !props.work.result()?.cancel_requested;
  return <section class="panel">
    <div class="panel-title"><h2>Acquire a model</h2><span class="subtle">{props.value.configuration.offline ? "Offline" : "Explicit consent"}</span></div>
    <Show when={props.value.capabilities.acquisition} fallback={<p class="subtle">Acquisition is not compiled into this binary.</p>}>
      <label class="field-label" for="pull-source">Source or approved recipe</label>
      <input id="pull-source" placeholder="Resolved repository or approved model" value={source()} onInput={event => { setSource(event.currentTarget.value); setPreview(null); }}/>
      <label class="field-label" for="pull-selection">Exact files or quantization</label>
      <textarea id="pull-selection" rows="4" placeholder={"model.gguf\nconfig.json\n—or quant:Q4_K_M"} value={selection()} onInput={event => { setSelection(event.currentTarget.value); setPreview(null); }}/>
      <p class="field-hint">For an approved recipe leave selection empty. For a provider, use one exact relative file per line or quant:NAME, with the full immutable commit. No implicit download, quota increase, eviction or load.</p>
      <div class="form-actions"><button disabled={!props.work.ready() || !valid()} onClick={async () => {
        const intent = {source:source().trim(),selection:selection()};
        setPreview(null);
        const receipt = await props.work.dispatch({kind:"pull_preview",...intent});
        // If the draft changed while the preview was running, do not offer
        // consent for either the new draft or an unseen old one.
        if (receipt && source().trim() === intent.source && selection() === intent.selection) setPreview({id:receipt.id,intent});
      }}>Preview pull</button></div>
      <Show when={matching()}>
        <div class="confirmation" role="group" aria-label="Confirm acquisition">
          <pre class="intent-preview">{props.work.result().message}</pre>
          <div class="form-actions">
            <button class="primary" disabled={!ready()} onClick={async () => {
              const intent = preview().intent;
              setPreview(null);
              const receipt = await props.work.dispatch({kind:"pull",...intent,confirm:true});
              if (receipt) props.navigate("Downloads");
            }}>Confirm pull</button>
            <button class="quiet" onClick={() => setPreview(null)}>Cancel</button>
          </div>
          <Show when={props.value.configuration.offline}><p class="field-hint">The host is offline. Acquisition cannot be admitted.</p></Show>
        </div>
      </Show>
    </Show>
  </section>;
}
// Discovery is explicit. Use the same owned management slot and typed
// results as Pull. Neither selecting a row nor typing a query acquires data.
function Discover(props) {
  const [source,setSource] = createSignal("");
  const [query,setQuery] = createSignal("");
  const [direct,setDirect] = createSignal("");
  const [page,setPage] = createSignal(null);
  const [repo,setRepo] = createSignal(null);
  const [repositoryPending,setRepositoryPending] = createSignal("");
  const [repositoryRequest,setRepositoryRequest] = createSignal("");
  const [files,setFiles] = createSignal([]);
  const [pending,setPending] = createSignal("");
  const [edit,setEdit] = createSignal(false);
  const [editor,setEditor] = createSignal(null);
  const [editorPending,setEditorPending] = createSignal("");
  const [editorAction,setEditorAction] = createSignal("");
  const [name,setName] = createSignal("");
  const [editingName,setEditingName] = createSignal("");
  const [kind,setKind] = createSignal("hugging_face");
  const [scope,setScope] = createSignal("");
  const [notice,setNotice] = createSignal("");
  const attached = () => !!props.value.attached;
  const sources = () => props.inventory()?.sources ?? [];
  const current = () => sources().find(row=>row.name===source() && row.enabled);
  const editingSources = () => attached() ? editor()?.entries ?? [] : sources();
  const editorReady = () => ready() && (!attached() || !!editor());
  const canManage = () => !attached() || props.value.capabilities.source_management;
  const ready = () => props.work.ready() && props.inventory()?.sources_available !== false;
  const remote = () => attached() ? props.value.capabilities.source_browse_online : props.value.capabilities.acquisition && !props.value.configuration.offline;
  const browsable = () => ready() && (!attached() || props.value.capabilities.browse_sources) && (!local() || (attached() ? current()?.configured : true));
  const local = () => current()?.kind==="local";
  const inspectable = () => ready() && (attached()?props.value.capabilities.source_repository:remote());
  const curated = () => props.inventory()?.curated?.[source()] ?? [];
  const rows = () => {
    const needle = query().trim().toLowerCase();
    return page()?.result.entries ?? curated().filter(row => !needle || (row.name + " " + (row.curated ?? "")).toLowerCase().includes(needle));
  };
  const selectSource = name => { setSource(name); setQuery(""); setPage(null); if (!attached()) { setRepo(null); setFiles([]); } setPending(""); };
  createEffect(() => {
    if (source() && !current()) selectSource("");
  });
  createEffect(on(() => props.inventory(), () => {
    if (attached()) { setPage(null); setPending(""); }
  }, {defer:true}));
  async function submit(request) {
    setPending("");
    setNotice("");
    const receipt = await props.work.dispatch(request);
    if (receipt) setPending(receipt.id);
  }
  createEffect(() => {
    const result=props.work.result();
    if (!result || result.id!==pending() || result.state==="running") return;
    if(result.state==="completed" && result.discovery?.kind==="page") {
      if(result.discovery.source===source()) { setPage(result.discovery); if (!attached()) { setRepo(null); setFiles([]); } }
    } else if(result.state==="completed" && result.discovery?.kind==="repository") {
      setRepo(result.discovery.result); setFiles([]);
    } else if(result.state!=="completed") setNotice(result.message ?? "Operation refused");
    else if(result.title==="Update sources") { setEdit(false); setEditingName(""); setName(""); setScope(""); setNotice("Sources updated."); }
    setPending("");
  });
  async function manage(request) {
    setEditorPending("");
    setEditorAction(request.kind);
    setNotice("");
    const receipt = await props.work.dispatch(request);
    if (receipt) setEditorPending(receipt.id);
  }
  const resetForm = () => { setEditingName(""); setName(""); setScope(""); };
  const readSources = () => manage({kind:"read_sources"});
  const toggleEditor = () => {
    if (edit()) { setEdit(false); setEditor(null); resetForm(); }
    else { setEdit(true); if (attached()) readSources(); }
  };
  createEffect(() => {
    const result = props.work.result();
    if (!result || result.id!==editorPending() || result.state==="running") return;
    if (result.state==="completed" && result.discovery?.kind==="sources") {
      setEditor({observed:result.discovery.observed,entries:result.discovery.entries.map(row=>({
        name:row.name,kind:row.kind,enabled:row.enabled,...(row.kind!=="local"&&row.scope?{scope:row.scope}:{})
      }))});
      setEdit(true); resetForm(); setNotice("Source configuration observed. Apply edits, then save changes.");
    } else if (result.state==="completed" && editorAction()==="replace_sources" && result.message==="Discovery sources updated") {
      setEdit(false); setEditor(null); resetForm(); setNotice("Sources updated.");
    } else if (result.state!=="completed") {
      setNotice((result.message??"Source configuration action refused.")+" Your draft is retained; use Refresh sources to read the host again.");
    } else {
      setNotice(result.message??"Original source outcome was not observed. Refresh sources before continuing.");
    }
    setEditorPending("");
  });
  const browse = (number=0,online=attached()?false:!local()) => {
    return submit({kind:"browse",source:source(),query:number?page()?.query??query():query(),page:number,cursor:number?page()?.result.next_cursor??null:null,online:number?page()?.online??online:online});
  };
  const open = async locator => {
    if (!attached()) return submit({kind:"repository",locator});
    setRepositoryPending(""); setRepositoryRequest(locator); setNotice("");
    const receipt = await props.work.dispatch({kind:"repository",locator});
    if (receipt) setRepositoryPending(receipt.id);
  };
  createEffect(() => {
    const result = props.work.result();
    if (!result || result.id!==repositoryPending() || result.state==="running") return;
    if (result.state==="completed" && result.discovery?.kind==="repository") {
      setRepo({...result.discovery.result,requested:repositoryRequest()}); setFiles([]);
      props.observeRepository?.(result.discovery.result);
    } else setNotice(result.message??"Repository inspection did not return an observation.");
    setRepositoryPending("");
  });
  const recipe = row => props.inventory()?.catalog?.find(c=>c.slug===row.curated)?.recipe;
  const save = entries => {
    if (attached()) { setEditor(previous=>({...previous,entries})); resetForm(); }
    else submit({kind:"save_sources",expected:sources(),entries});
  };
  const saveChanges = () => manage({kind:"replace_sources",observed:editor().observed,entries:editor().entries.map(row=>({
    name:row.name,kind:row.kind,enabled:row.enabled,...(row.kind!=="local"&&row.scope?{scope:row.scope}:{})
  }))});
  const attachedSelection = () => {
    const match=repo()?.locator?.match(/^(hf|gh):([^@]+)@([0-9a-fA-F]{40})$/);
    return match ? {kind:"files",provider:match[1]==="hf"?"hugging_face":"github",repository:match[2],revision:match[3],paths:[...files()],subfolder:null} : null;
  };
  const total = () => {
    const selected=repo()?.files.filter(f=>files().includes(f.path)) ?? [];
    return selected.some(f=>f.bytes==null) ? null : selected.reduce((n,f)=>n+BigInt(f.bytes),0n);
  };
  return <section class="panel">
    <div class="panel-title"><h2>Discover</h2><Show when={canManage()}><button disabled={!ready()} onClick={toggleEditor}>{edit()?"Done":"Manage sources"}</button></Show></div>
    <Show when={attached()}><p class="field-hint">Host source observations and catalog metadata. Browsing does not download model weights or grant execution. Local roots remain private.</p></Show>
    <Show when={notice()}><p class="notice">{notice()}</p></Show>
    <Show when={canManage() && edit()}>
      <div class="stack">
        <Show when={attached()}>
          <div class="form-actions"><button disabled={!editorReady()} onClick={saveChanges}>Save changes</button><button disabled={!ready()} onClick={readSources}>Refresh sources</button></div>
          <p class="field-hint">Edits stay in this form until Save changes. Refresh sources replaces the draft with a new host observation. Local directory roots remain private.</p>
          <Show when={!editor()}><p class="subtle">Waiting for an explicit source configuration observation.</p></Show>
        </Show>
        <For each={editingSources()}>{s=><div class="form-actions"><span class="mono wrap">{s.name} · {s.kind}{s.scope?" · "+s.scope:""}</span>
          <button disabled={!editorReady()} onClick={()=>save(editingSources().map(row=>row.name===s.name?{...row,enabled:!row.enabled}:row))}>{s.enabled?"Disable":"Enable"}</button>
          <Show when={s.kind!=="local"}><button disabled={!editorReady()} onClick={()=>{setEditingName(s.name);setName(s.name);setKind(s.kind);setScope(s.scope??"");}}>Edit</button></Show>
          <button disabled={!editorReady()} onClick={()=>save(editingSources().filter(row=>row.name!==s.name))}>Remove</button></div>}</For>
        <label class="field-label" for="discovery-name">Source name</label><input id="discovery-name" value={name()} onInput={e=>setName(e.currentTarget.value)} placeholder="my-model-hub"/>
        <label class="field-label" for="discovery-kind">Provider</label><select id="discovery-kind" value={kind()} onChange={e=>setKind(e.currentTarget.value)}><option value="hugging_face">Hugging Face</option><option value="github">GitHub</option></select>
        <label class="field-label" for="discovery-scope">Namespace or repository (optional)</label><input id="discovery-scope" value={scope()} onInput={e=>setScope(e.currentTarget.value)} placeholder="Qwen"/>
        <div class="form-actions"><button disabled={!editorReady() || !name().trim() || editingSources().some(s=>s.name===name().trim()&&s.name!==editingName())} onClick={()=>{
          const previous=editingSources().find(s=>s.name===editingName());
          const next={name:name().trim(),kind:kind(),...(scope().trim()?{scope:scope().trim()}:{}),enabled:previous?.enabled??true};
          save(previous?editingSources().map(s=>s.name===previous.name?next:s):[...editingSources(),next]);
        }}>{editingName()?(attached()?"Apply source":"Save source"):"Add source"}</button><Show when={editingName()}><button onClick={()=>{setEditingName("");setName("");setScope("");}}>Cancel edit</button></Show></div>
        <p class="field-hint">Local directory roots are configured from the native client or CLI. Removing a source does not delete models.</p>
      </div>
    </Show>
    <div class="split">
      <div class="entries">
        <h3>Sources</h3>
        <For each={sources().filter(s=>s.enabled)}>{s=><button classList={{row:true,selected:s.name===source()}} disabled={!ready()} onClick={()=>selectSource(s.name)}><span class="row-main">{s.name}</span><span class="subtle">{({hugging_face:"Hugging Face",github:"GitHub",local:"Local folder"})[s.kind]}</span></button>}</For>
      </div>
      <div>
        <Show when={current()} fallback={<p class="subtle">Select a source to browse repositories or folders.</p>}>
          <div class="form-actions"><input aria-label="Repository query" placeholder={local()?"Filter folder":"Search repositories"} value={query()} onInput={e=>setQuery(e.currentTarget.value)} onKeyDown={e=>{if(e.key==="Enter" && browsable() && (attached()||local()||remote())) browse();}}/>
            <button disabled={!browsable() || !(attached()||local()||remote())} onClick={()=>browse()}>{local()?"Browse folder":attached()?"Browse recommendations":"Search"}</button>
            <Show when={attached()&&!local()}><button disabled={!browsable()||!remote()} onClick={()=>browse(0,true)}>Search online</button></Show></div>
          <Show when={local() && !(attached()?current().configured:current().scope)}><p class="field-hint">Configure a local directory using the native client or CLI.</p></Show>
          <Show when={attached() && page()}><p class="field-hint">{page().online?"Online metadata":"Local metadata"} · page {page().page+1} · query {page().query || "(all)"}</p></Show>
          <For each={rows()}>{row=><div class="row">
            <span class="row-main wrap">{row.name}</span><span class="subtle">{row.payload_hold?"Payload hold":row.curated?"Recommended":row.bytes==null?"":amount(row.bytes)}</span>
            <div class="form-actions">
              <Show when={!local() && (!attached() || props.value.capabilities.source_repository)}><button disabled={!inspectable()||!row.locator} onClick={()=>open(row.locator)}>Browse files</button></Show>
              <Show when={!attached()&&!row.payload_hold && recipe(row)}><button disabled={!ready()} onClick={()=>props.choose(row.curated,"")}>Use approved recipe</button></Show>
              <Show when={local()}><span class="subtle">{attached()?"Host metadata only":"Load from the native client"}</span></Show>
            </div>
          </div>}</For>
          <Show when={page()?.result.more}><button disabled={!browsable() || (page()?.online && !remote())} onClick={()=>browse(page().page+1)}>Next page</button></Show>
        </Show>
      </div>
    </div>
    <Show when={!attached() || props.value.capabilities.source_repository}>
    <div class="form-actions"><input aria-label="Open repository URL" placeholder="Repository URL or hf:/gh: locator" value={direct()} onInput={e=>setDirect(e.currentTarget.value)}/>
      <button disabled={!inspectable()||!direct().trim()} onClick={()=>open(direct().trim())}>{attached()?"Inspect repository":"Open source"}</button></div>
    </Show>
    <Show when={repositoryPending()}><p class="field-hint">Inspecting remote repository metadata…</p></Show>
    <Show when={repo()}>{r=><section>
      <div class="panel-title"><h3 class="wrap">{r().locator}</h3><button onClick={()=>{setRepo(null);setFiles([]);}}>Close</button></div>
      <Show when={r().payload_hold}><p class="notice">Payload hold — acquisition unavailable.</p></Show>
      <Show when={attached()}>
        <p class="field-hint">Pinned repository metadata. No model weights downloaded; file listing does not qualify execution or source closure.</p>
        <Facts items={[["Requested",r().requested],["Pinned source",r().locator],["Files",r().files.length],["Catalog target",r().curated??"Not catalogued"]]}/>
        <div class="entries" style={{"max-height":"25rem","overflow":"auto"}}>
          <table style={{"width":"100%","border-collapse":"collapse"}}>
            <thead><tr><th scope="col" style={{"text-align":"left"}}>Repository path</th><th scope="col" style={{"text-align":"left"}}>Role</th><th scope="col" style={{"text-align":"right"}}>Observed size</th></tr></thead>
            <tbody><For each={r().files}>{file=><tr><td class="mono wrap" style={{"padding":"0.5rem"}}><Show when={props.value.capabilities.acquisition_preview || props.value.capabilities.acquisition_pull}><input type="checkbox" aria-label={"Select "+file.path} disabled={r().payload_hold || !ready()} checked={files().includes(file.path)} onChange={event=>setFiles(old=>event.currentTarget.checked?[...old,file.path]:old.filter(path=>path!==file.path))}/>{" "}</Show>{file.path}</td><td style={{"padding":"0.5rem"}}>{file.role}</td><td style={{"padding":"0.5rem","text-align":"right"}}>{repositoryAmount(file.bytes)}</td></tr>}</For></tbody>
          </table>
          <Show when={!r().files.length}><p class="subtle">No repository files reported.</p></Show>
        </div>
        <Show when={props.value.capabilities.acquisition_preview || props.value.capabilities.acquisition_pull}><div class="form-actions"><button disabled={!ready() || r().payload_hold || !files().length || files().length>64 || !attachedSelection()} onClick={()=>props.chooseAcquisition(attachedSelection())}>Use selected files</button><span class="subtle">{files().length} selected · {repositoryAmount(total())} observed</span></div></Show>
      </Show>
      <Show when={!attached()}>

      <Show when={!r().payload_hold && recipe(r())}><button disabled={!ready()} onClick={()=>props.choose(r().curated,"")}>Use approved original recipe</button></Show>
      <Show when={!r().payload_hold}>
        <h4>Model variants</h4>
        <For each={r().files.filter(f=>f.role==="weights" || (f.role==="index" && f.path.endsWith(".safetensors.index.json")))}>{file=>
          <div class="row"><span class="row-main wrap">{file.path}</span><span class="subtle">{amount(file.bytes)} · selected file</span>
            <button disabled={!ready()} onClick={()=>props.choose(r().locator,file.path)}>Select model</button></div>}</For>
      </Show>
      <h4>Advanced file selection</h4>
      <div class="entries" style={{"max-height":"25rem","overflow-y":"auto"}}>
        <For each={r().files}>{file=><label class="row"><span class="row-main wrap"><input type="checkbox" disabled={r().payload_hold||!ready()} checked={files().includes(file.path)} onChange={e=>setFiles(old=>e.currentTarget.checked?[...old,file.path]:old.filter(p=>p!==file.path))}/> {file.path}</span><span class="subtle">{file.role} · {amount(file.bytes)}</span></label>}</For>
      </div>
      <div class="form-actions"><button disabled={!ready()||r().payload_hold||!files().length} onClick={()=>props.choose(r().locator,files().join("\n"))}>Use selected files</button><span class="subtle">{files().length} selected · {repositoryAmount(total())} observed</span></div>
      <p class="field-hint">File listing is metadata only. The original resolver validates exact selection and closure before acquisition. Select a complete model or use an approved recipe.</p>
      </Show>
    </section>}</Show>
    <Show when={attached() && props.inventory()?.catalog?.length}>
      <h3>Host catalog</h3>
      <p class="field-hint">Original target descriptions. Listed support is advisory; loading and acquisition require their own native operations.</p>
      <For each={props.inventory()?.catalog}>{target=><details class="panel">
        <summary>{target.slug} · {target.task}{target.payload_hold?" · Payload hold":""}</summary>
        <Facts items={[["Repository",target.repository??"Unverified"],["Source layout",target.source_layout],["Source status",target.source_status],["Execution",target.execution_status]]}/>
        <p class="note">{target.note}</p>
        <Show when={props.value.capabilities.acquisition_preview || props.value.capabilities.acquisition_pull}><button disabled={!ready() || target.payload_hold} onClick={()=>props.chooseAcquisition({kind:"catalog",target:target.slug})}>Use catalog target</button></Show>
      </details>}</For>
    </Show>
  </section>;
}
export function Models(props) {
  const [shelf,setShelf] = createSignal("cached");
  const [selected,setSelected] = createSignal("");
  const [query,setQuery] = createSignal("");
  const source = createSignal("");
  const [acquisitionDraft,setAcquisitionDraft] = createSignal(null);
  const [heldRepositories,setHeldRepositories] = createSignal([]);
  const observeRepository = row => {
    const match=row.locator?.match(/^(hf|gh):([^@]+)@([0-9a-fA-F]{40})$/);
    if (row.payload_hold && match) setHeldRepositories(old=>[...new Set([...old,(match[1]==="hf"?"hugging_face":"github")+":"+match[2]])]);
  };
  const chooseAcquisition = request => setAcquisitionDraft({request});
  const [recipeRevision,bumpRecipe] = createSignal(0);
  const [selectionDraft,setSelectionDraft] = createSignal("");
  const choose = (locator,selection) => { source[1](locator); setSelectionDraft(selection); bumpRecipe(n=>n+1); document.getElementById("pull-source")?.focus(); };
  const inventory = () => props.inventory.value("models");
  const shelves = () => props.value.attached
    ? [...(props.value.capabilities.cache_inventory?["cached"]:[]),...(props.value.capabilities.source_inventory?["catalog"]:[]),...(props.value.capabilities.partial_inventory?["partial"]:[])]
    : ["cached","catalog","partial"];
  createEffect(() => { if (!shelves().includes(shelf())) setShelf(shelves()[0]??"cached"); });
  const key = row => row.digest ?? row.slug ?? row.observation_position ?? row.key;
  const title = row => row.slug ?? row.repository ?? "Partial checkpoint";
  const rows = createMemo(() => (inventory()?.[shelf()] ?? []).map((row, index) => shelf() === "partial"
    ? {...row, observation_position:(BigInt(inventory()?.partial_offset ?? "0") + BigInt(index)).toString()}
    : row).filter(row => {
    const needle = query().trim().toLowerCase();
    return !needle || (title(row) + " " + (row.key ?? key(row)) + " " + (row.repository ?? "")).toLowerCase().includes(needle);
  }));
  const chosen = createMemo(() => rows().find(row => key(row) === selected()));
  createEffect(() => {
    if (!chosen()) setSelected(rows()[0] ? key(rows()[0]) : "");
  });
  const observed = () => props.inventory.state() === "ready" && !!inventory();
  return <>
    <InventoryNotice inventory={props.inventory}/>
    <Show when={inventory()?.warning}><p class="notice">{inventory().warning}</p></Show>
    <Show when={inventory()?.partial_warning}><p class="notice" role="alert">{inventory().partial_warning}</p></Show>
    <div class="shelves" role="group" aria-label="Model shelf"><For each={shelves()}>{name => <button classList={{selected:shelf() === name}} aria-pressed={shelf() === name} onClick={() => { setShelf(name); setSelected(""); setQuery(""); }}>{({cached:"Local",catalog:"Discover",partial:"Transfers"})[name]}</button>}</For></div>
    <div hidden={shelf()!=="catalog"}><Discover value={props.value} work={props.work} inventory={inventory} choose={choose} chooseAcquisition={chooseAcquisition} observeRepository={observeRepository}/></div>
    <Show when={shelf()!=="catalog"}>
    <div class="split">
      <section class="panel entries">
        <div class="panel-title"><h2>{props.value.attached ? shelf() === "partial" ? "Host transfer checkpoints" : "Host cache" : "Model inventory"}</h2></div>
        <Show when={props.value.attached}>
          <Show when={shelf() === "partial"} fallback={<>
          <div class="form-actions">
            <button disabled={!observed() || inventory()?.after == null} onClick={() => props.inventory.page(null)}>First page</button>
            <button disabled={!observed() || !inventory()?.next} onClick={() => props.inventory.page(inventory().next)}>Next page</button>
          </div>
          <p class="field-hint">One page of host metadata. Listing does not authenticate payloads or grant execution.</p>
          </>}>
            <div class="form-actions">
              <button disabled={!observed() || inventory()?.partial_offset === "0"} onClick={() => props.inventory.partialPage("0")}>First page</button>
              <button disabled={!observed() || inventory()?.partial_next == null} onClick={() => props.inventory.partialPage(inventory().partial_next)}>Next page</button>
            </div>
            <p class="field-hint">Read-only cold metadata. Each page rereads the host; changes may repeat or omit observations. Refresh starts at the first page.</p>
          </Show>
        </Show>
        <label class="field-label" for="model-search">Search sources</label>
        <input id="model-search" value={query()} onInput={event => setQuery(event.currentTarget.value)} placeholder="Name or exact identity"/>
        <Show when={rows().length} fallback={<p class="field-hint">{inventory() ? "No matching observations." : "Waiting for cold model inventory."}</p>}>
          <For each={rows()}>{row =>
            <button classList={{row:true,selected:selected() === key(row)}} onClick={() => setSelected(key(row))} aria-pressed={selected() === key(row)}>
              <span class="row-main">{title(row)}</span>
              <span class="subtle mono wrap">{row.digest ?? row.key ?? row.source_status}</span>
              <Show when={row.bytes != null}><span class="subtle">{shelf() === "partial" ? repositoryAmount(row.bytes) : amount(row.bytes)}{row.total != null ? " / " + (shelf() === "partial" ? repositoryAmount(row.total) : amount(row.total)) : ""}</span></Show>
            </button>
          }</For>
        </Show>
      </section>
      <Show when={chosen() && selected()} keyed>{identity =>
        <section class="panel">
          <h2>{title(chosen())}</h2>
          <Switch>
            <Match when={shelf() === "cached"}>
              <Facts items={[["Snapshot", "sha256:"+identity],["Provider", chosen().provider],["Repository",chosen().repository],["Revision",chosen().revision],["Files",chosen().files],["Bytes",amount(chosen().bytes)],["Execution",chosen().route ?? "Unobserved"],["Verification","Payloads not verified by listing"]]}/>
              <CachedActions digest={identity} observation={inventory()} refusal={chosen().route_refusal} ready={observed()} value={props.value} work={props.work} navigate={props.navigate} executionChoices={chosen().execution_choices ?? inventory()?.execution_choices}/>
            </Match>
            <Match when={shelf() === "catalog"}>
              <Facts items={[["Target",identity],["Task",chosen().task],["Repository",chosen().repository ?? "Unverified"],["Source layout",chosen().source_layout],["Source status",chosen().source_status],["Execution",chosen().execution_status]]}/>
              <p class="note">{chosen().payload_hold ? "Payload hold; no catalog acquisition." : chosen().note}</p>
              <Show when={chosen().recipe}>{recipe =>
                <><Facts items={[["Approved snapshot",recipe().snapshot],["Bytes",amount(recipe().bytes)],["Pinned revision",recipe().revision]]}/>
                <button disabled={!observed()} onClick={() => { source[1](identity); bumpRecipe(n=>n+1); }}>Use approved recipe</button></>
              }</Show>
            </Match>
            <Match when={shelf() === "partial"}>
              <Facts items={[["Checkpoint key",chosen().key],["Observed prefix",repositoryAmount(chosen().bytes)],["Expected",repositoryAmount(chosen().total)]]}/>
              <Show when={props.value.attached} fallback={<p class="note">Checkpoint metadata is not a verified or inactive attempt. Repeat the original pinned pull intent below to revalidate and resume; the key itself cannot authorize a transfer.</p>}>
                <p class="note">Recorded sizes do not verify payloads or establish whether an attempt is active or resumable. This observation grants no transfer or checkpoint control.</p>
              </Show>
            </Match>
          </Switch>
        </section>
      }</Show>
    </div>
    </Show>
    <Show when={!props.value.attached}><PullForm value={props.value} work={props.work} source={source} recipeRevision={recipeRevision} selectionDraft={selectionDraft} navigate={props.navigate}/></Show>
    <Show when={props.value.attached && (props.value.capabilities.acquisition_preview || props.value.capabilities.acquisition_pull)}><AttachedAcquisition value={props.value} work={props.work} inventory={inventory} draft={acquisitionDraft} heldRepositories={heldRepositories}/></Show>
  </>;
}
export function Devices(props) {
  const [selected,setSelected] = createSignal("");
  const [source,setSource] = props.source;
  const inventory = () => props.inventory.value("devices");
  const rows = () => inventory()?.devices ?? [];
  const chosen = createMemo(() => rows().find(row => row.id === selected()));
  createEffect(() => { if (!chosen()) setSelected(rows()[0]?.id ?? ""); });
  const exact = () => source().trim().replace(/^sha256:/,"");
  const ready = () => props.value.capabilities.cache && props.inventory.state() === "ready" && props.work.ready() && digestValid(exact());
  const request = kind => ({kind,digest:exact(),device:selected()});
  return <>
    <InventoryNotice inventory={props.inventory}/>
    <div class="split">
      <section class="panel entries">
        <div class="panel-title"><h2>Physical inventory</h2></div>
        <Show when={inventory()}><p class="subtle">Observed {new Date(Number(inventory().observed_unix_ms)).toLocaleString()}</p></Show>
        <For each={rows()}>{row =>
          <button classList={{row:true,selected:selected() === row.id}} aria-pressed={selected() === row.id} onClick={() => setSelected(row.id)}>
            <span class="row-main">{row.id}</span><span class="subtle">{row.class} · {row.vendor}</span>
          </button>
        }</For>
        <Show when={!rows().length}><p class="field-hint">No physical observations reported.</p></Show>
      </section>
      <Show when={chosen()}>{row =>
        <section class="panel">
          <h2>{row().id}</h2>
          <Facts items={[["Class",row().class],["Vendor",row().vendor],["Backend observations",row().backends.join(", ") || "None"],["Capacity",amount(row().ceiling)],["Available",amount(row().available)],["Provenance",row().provenance],["Exclusion",row().exclusion ?? "No observed hardware exclusion; not a source-qualified capability"]]}/>
          <Show when={props.value.attached}><p class="field-hint">Read-only host observations. Capacity and backend metadata do not qualify a source for execution.</p></Show>
          <Show when={!props.value.attached}>
          <label class="field-label" for="device-source">Exact cached snapshot digest</label>
          <input id="device-source" placeholder="sha256:…" value={source()} onInput={event=>setSource(event.currentTarget.value)}/>
          <p class="field-hint">Choose a cached model from Models or enter its full digest. The selected profile and original resident planner determine eligibility; no implicit fallback or persistent device change.</p>
          <Show when={!props.value.capabilities.cache}><p class="field-hint">Cache-backed device actions are unavailable in this build.</p></Show>
          <div class="form-actions">
            <button disabled={!ready()} onClick={()=>props.work.dispatch(request("check_fit"))}>Check source / device</button>
            <button disabled={!ready() || props.value.runtime.status.phase !== "empty"} onClick={()=>props.work.dispatch(request("load_on_device"))}>Load on device</button>
          </div>
          </Show>
        </section>
      }</Show>
    </div>
  </>;
}
