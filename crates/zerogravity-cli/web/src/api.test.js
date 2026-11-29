import { test } from "node:test";
import assert from "node:assert/strict";
import { takeKey, eventDecoder, inventory, config } from "./api.js";

test("private fragment consumed without query or persistent local authority", () => {
  const data = new Map();
  const storage = { getItem: key => data.get(key), setItem: (key,value) => data.set(key,value), removeItem: key => data.delete(key) };
  const token = "a".repeat(64);
  let replaced;
  const history = { replaceState: (_, unused, path) => { replaced = path; } };
  assert.equal(takeKey({ hash: "#control=" + token, pathname: "/ui/" }, history, storage), token);
  assert.equal(replaced, "/ui/");
  assert.equal(takeKey({ hash: "", pathname: "/ui/" }, history, storage), token);
  assert.equal(takeKey({ hash: "#control=wrong", pathname: "/ui/" }, history, storage), "");
  assert.equal(data.size, 0);
});

test("coalesced event frames survive fragmented delivery and resync", () => {
  const refreshes = [];
  const decode = eventDecoder(kind => refreshes.push(kind));
  decode("event: re");
  decode("fresh\ndata: {}\n\n: keepalive\n\n");
  decode("event: resync\ndata: {}");
  decode("\n\n");
  decode("event: models\ndata: {}\n\nevent: dev");
  decode("ices\ndata: {}\n\nevent: configuration\ndata: {}\n\nevent: logs\ndata: {}\n\n");
  assert.deepEqual(refreshes, ["refresh", "resync", "models", "devices", "configuration", "logs"]);
  assert.throws(() => decode("x".repeat(16385)), /bound/);
});

// Exact decimal identity comparison is independent of JavaScript number range.
import { newerId } from "./work-state.js";
test("action identity ordering never coerces u64 to Number", () => {
  assert.equal(newerId("9007199254740992","9007199254740993"),"9007199254740993");
  assert.equal(newerId("999","1000"),"1000");
  assert.equal(newerId(null,"18446744073709551615"),"18446744073709551615");
});

test("cache pages accept only exact model cursors and retain one bounded request", async () => {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (path, options) => {
    calls.push({path, options});
    return {ok:true, json:async () => ({cached:[], next:null})};
  };
  try {
    const credential = "a".repeat(64);
    const cursor = "b".repeat(64);
    await inventory(credential, undefined, "models");
    await inventory(credential, undefined, "models", cursor);
    await inventory(credential, undefined, "devices");
    assert.deepEqual(calls.map(call => call.path), [
      "/zg/control/inventory/models",
      "/zg/control/inventory/models?after=" + cursor,
      "/zg/control/inventory/devices",
    ]);
    for (const [kind, after] of [["models","../host-cache"],["models","B".repeat(64)],["devices",cursor]]) {
      await assert.rejects(inventory(credential, undefined, kind, after), /Invalid inventory cursor/);
    }
    assert.equal(calls.length, 3);
    assert.ok(calls.every(call => call.options.method === "GET" && call.options.credentials === "omit"));
  } finally { globalThis.fetch = original; }
});

test("partial pages carry an independent bounded position without number coercion", async () => {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (path, options) => {
    calls.push({path, options});
    return {ok:true, json:async () => ({partial:[], partial_next:null})};
  };
  try {
    const credential = "a".repeat(64);
    const digest = "b".repeat(64);
    await inventory(credential, undefined, "models", null, "0");
    await inventory(credential, undefined, "models", digest, "32");
    await inventory(credential, undefined, "models", digest, "4096");
    assert.deepEqual(calls.map(call => call.path), [
      "/zg/control/inventory/models?partial_offset=0",
      "/zg/control/inventory/models?after=" + digest + "&partial_offset=32",
      "/zg/control/inventory/models?after=" + digest + "&partial_offset=4096",
    ]);
    for (const cursor of [0, "", "00", "01", "-1", "+1", "1.0", "1e2", "4097", "18446744073709551615", "32&limit=64", "../cache"]) {
      await assert.rejects(inventory(credential, undefined, "models", null, cursor), /Invalid partial inventory cursor/);
    }
    await assert.rejects(inventory(credential, undefined, "devices", null, "0"), /Invalid partial inventory cursor/);
    assert.equal(calls.length, 3);
    assert.ok(calls.every(call => call.options.method === "GET" && call.options.cache === "no-store"));
  } finally { globalThis.fetch = original; }
});


test("profile pages and document reads accept names without path or query authority", async () => {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (path, options) => {
    calls.push({path, options});
    return {ok:true, json:async () => ({profiles:[], active:"default", next:null})};
  };
  try {
    const credential = "a".repeat(64);
    await inventory(credential, undefined, "profiles");
    await inventory(credential, undefined, "profiles", "default");
    await inventory(credential, undefined, "profiles", "work.station-2");
    await config(credential, undefined, "@active");
    await config(credential, undefined, "work.station-2");
    assert.deepEqual(calls.map(call => call.path), [
      "/zg/control/inventory/profiles",
      "/zg/control/inventory/profiles?after=default",
      "/zg/control/inventory/profiles?after=work.station-2",
      "/zg/control/config/@active",
      "/zg/control/config/work.station-2",
    ]);
    for (const name of ["", ".", "..", "../host", "/host/config.yaml", "%2e%2e", "work&after=default", "work?root=/host", "UPPER", "a".repeat(129), null]) {
      if (name != null) await assert.rejects(inventory(credential, undefined, "profiles", name), /Invalid inventory cursor/);
      await assert.rejects(config(credential, undefined, name), /Invalid profile identity/);
    }
    await assert.rejects(inventory(credential, undefined, "profiles", "default", "0"), /Invalid partial inventory cursor/);
    assert.equal(calls.length, 5);
    assert.ok(calls.every(call => call.options.method === "GET" && call.options.credentials === "omit"));
  } finally { globalThis.fetch = original; }
});
