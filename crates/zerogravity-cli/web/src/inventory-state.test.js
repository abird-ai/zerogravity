import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

// Node defaults to Solid's server runtime, whose effects do not run. Exercise
// the actual browser controller under the package's browser export condition.
if (!process.execArgv.includes("--conditions=browser")) {
  test("cold inventory browser controller", () => {
    const result = spawnSync(process.execPath, ["--conditions=browser", "--test", fileURLToPath(import.meta.url)], {encoding:"utf8"});
    assert.equal(result.status, 0, result.stdout + result.stderr);
  });
} else {
  const { createRoot, createSignal } = await import("solid-js");
  const { createInventory } = await import("./inventory-state.js");
  const settled = () => new Promise(resolve => setImmediate(resolve));
  const credential = "a".repeat(64);
  const digest = "b".repeat(64);

  async function fixture(run) {
    const original = globalThis.fetch;
    const requests = [];
    let dispose;
    globalThis.fetch = (path, options) => new Promise((resolve, reject) => {
      requests.push({path, options, resolve:data => resolve({ok:true, json:async () => data}), reject});
    });
    try {
      let inventory, invalidate, setView, setKey, setTarget;
      createRoot(cleanup => {
        dispose = cleanup;
        const [key, changeKey] = createSignal(credential);
        const [view, changeView] = createSignal("Models");
        const [target, changeTarget] = createSignal("@active");
        const [revision, changeRevision] = createSignal(0);
        setView = changeView;
        setKey = changeKey;
        setTarget = changeTarget;
        invalidate = () => changeRevision(value => value + 1);
        inventory = createInventory(key, {inventoryRevision:revision}, view, () => assert.fail("unexpected unauthorized response"), target);
      });
      await settled();
      await run({inventory, requests, invalidate, setView, setKey, setTarget});
    } finally {
      dispose?.();
      globalThis.fetch = original;
    }
  }

  test("cache and partial cursors stay independent, and owner refresh resets both", async () => {
    await fixture(async ({inventory, requests, invalidate}) => {
      assert.equal(requests.length, 1);
      assert.equal(requests[0].path, "/zg/control/inventory/models");
      requests[0].resolve({cached:[], partial:[], partial_offset:"0"});
      await settled();
      inventory.partialPage("32");
      assert.equal(requests[1].path, "/zg/control/inventory/models?partial_offset=32");
      requests[1].resolve({cached:[], partial:[], partial_offset:"32"});
      await settled();
      inventory.page(digest);
      assert.equal(requests[2].path, "/zg/control/inventory/models?after=" + digest + "&partial_offset=32");
      requests[2].resolve({cached:[], partial:[], after:digest, partial_offset:"32"});
      await settled();
      inventory.partialPage("0");
      assert.equal(requests[3].path, "/zg/control/inventory/models?after=" + digest + "&partial_offset=0");
      requests[3].resolve({cached:[], partial:[], after:digest, partial_offset:"0"});
      await settled();
      invalidate();
      assert.equal(requests[4].path, "/zg/control/inventory/models");
      requests[4].resolve({cached:[], partial:[], partial_offset:"0"});
      await settled();
      assert.equal(inventory.state(), "ready");
      assert.equal(requests.length, 5);
    });
  });

  test("refresh racing a page suppresses superseded results and coalesces one cold read", async () => {
    await fixture(async ({inventory, requests, invalidate}) => {
      const previous = {cached:[{digest}], partial:[], partial_offset:"0"};
      requests[0].resolve(previous);
      await settled();
      inventory.partialPage("32");
      invalidate();
      invalidate();
      assert.equal(requests.length, 2);
      requests[1].resolve({cached:[], partial:[{key:digest, bytes:"9007199254740993", total:"18446744073709551615"}], partial_offset:"32"});
      await settled();
      assert.equal(requests.length, 3);
      assert.equal(requests[2].path, "/zg/control/inventory/models");
      assert.equal(inventory.value("models"), previous);
      assert.equal(inventory.state(), "loading");
      const refreshed = {cached:[{digest}], partial:[], partial_offset:"0", partial_warning:"Partial inventory unavailable"};
      requests[2].resolve(refreshed);
      await settled();
      assert.equal(inventory.value("models"), refreshed);
      assert.equal(inventory.state(), "ready");
    });
  });

  test("shelf and credential changes abort old reads and discard their late results", async () => {
    await fixture(async ({inventory, requests, setView, setKey}) => {
      setView("Devices");
      assert.equal(requests[0].options.signal.aborted, true);
      assert.equal(requests[1].path, "/zg/control/inventory/devices");
      requests[0].resolve({cached:[{digest}], partial:[]});
      const devices = {devices:[]};
      requests[1].resolve(devices);
      await settled();
      assert.equal(inventory.value("models"), undefined);
      assert.equal(inventory.value("devices"), devices);
      setView("Models");
      assert.equal(requests[2].path, "/zg/control/inventory/models");
      setKey("");
      assert.equal(requests[2].options.signal.aborted, true);
      requests[2].resolve({cached:[{digest}], partial:[]});
      await settled();
      assert.equal(inventory.value("models"), undefined);
      assert.equal(inventory.value("devices"), undefined);
      assert.equal(inventory.state(), "idle");
      assert.equal(requests.length, 3);
    });
  });

  test("profile page refresh resets its safe-name cursor and suppresses superseded pages", async () => {
    await fixture(async ({inventory, requests, invalidate, setView}) => {
      setView("Profiles");
      assert.equal(requests[0].options.signal.aborted, true);
      assert.equal(requests[1].path, "/zg/control/inventory/profiles");
      const first = {profiles:["default","work"], active:"default", next:"work", attached:true};
      requests[1].resolve(first);
      await settled();
      inventory.page("work");
      assert.equal(requests[2].path, "/zg/control/inventory/profiles?after=work");
      invalidate();
      invalidate();
      requests[2].resolve({profiles:["later"], active:"default", after:"work", next:null, attached:true});
      await settled();
      assert.equal(inventory.value("profiles"), first);
      assert.equal(requests[3].path, "/zg/control/inventory/profiles");
      requests[3].resolve(first);
      await settled();
      inventory.page("work");
      requests[4].resolve({profiles:["later"], active:"default", after:"work", next:null, attached:true});
      await settled();
      inventory.page(null);
      assert.equal(requests[5].path, "/zg/control/inventory/profiles");
      requests[5].resolve(first);
      await settled();
      assert.equal(inventory.state(), "ready");
      assert.equal(requests.length, 6);
    });
  });

  test("changing the observed profile aborts and discards another target's late read", async () => {
    await fixture(async ({inventory, requests, setView, setTarget}) => {
      setView("Config");
      assert.equal(requests[1].path, "/zg/control/config/@active");
      setTarget("work");
      assert.equal(requests[1].options.signal.aborted, true);
      assert.equal(requests[2].path, "/zg/control/config/work");
      requests[1].resolve({snapshot:"old", profile:"default", active:true});
      const selected = {snapshot:"current", profile:"work", active:false};
      requests[2].resolve(selected);
      await settled();
      assert.equal(inventory.value("config"), selected);
      setTarget("default");
      assert.equal(inventory.value("config"), undefined);
      assert.equal(requests[3].path, "/zg/control/config/default");
      requests[3].resolve({snapshot:"default", profile:"default", active:true});
      await settled();
      assert.equal(inventory.value("config").snapshot, "default");
      assert.equal(requests.length, 4);
    });
  });

}
