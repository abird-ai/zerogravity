// Attached acquisition submits complete native intents through the shared action slot.
import { createEffect, createMemo, createSignal, on, For, Show } from "solid-js";

const immutable = revision => /^[0-9a-fA-F]{40}$/.test(revision);
const textBytes = text => new TextEncoder().encode(text).length;
const exactBytes = value => value == null ? "Unknown" : BigInt(value).toLocaleString() + " bytes";
const operationId = value => value ? "Service " + value.service + " · operation " + value.sequence : "Not reported";
function Facts(props) {
  return <dl class="facts"><For each={props.items}>{([name,value]) => <><dt>{name}</dt><dd class="wrap">{value}</dd></>}</For></dl>;
}
export function AcquisitionResult(props) {
  const receipt = () => props.receipt;
  const value = () => receipt()?.value;
  return <Show when={receipt()}>
    <Facts items={[["Native operation",operationId(receipt().operation_id)]]}/>
    <Show when={receipt().kind === "acquired"}>
      <div aria-label="Acquired source">
        <Facts items={[["Snapshot",value().snapshot],["Native selector",value().selector],["Provider",value().provider ?? "Not reported"],["Repository",value().repository ?? "Not reported"],["Revision",value().revision],["Files",value().files],["Bytes",exactBytes(value().total_bytes)]]}/>
        <p class="field-hint">Published in the original host cache. Use its native selector with the host cache context. Acquisition does not load a model.</p>
      </div>
    </Show>
  </Show>;
}
export function AttachedAcquisition(props) {
  const [kind,setKind] = createSignal("files");
  const [provider,setProvider] = createSignal("hugging_face");
  const [repository,setRepository] = createSignal("");
  const [revision,setRevision] = createSignal("main");
  const [paths,setPaths] = createSignal("");
  const [tag,setTag] = createSignal("");
  const [subfolder,setSubfolder] = createSignal("");
  const [target,setTarget] = createSignal("");
  const [offline,setOffline] = createSignal(true);
  const [preview,setPreview] = createSignal(null);
  const [confirmation,setConfirmation] = createSignal(null);
  const catalog = () => props.inventory()?.catalog ?? [];
  const recipe = () => catalog().find(row => row.slug === target().trim());
  const hostOffline = () => !!props.value.configuration.offline;
  const previewOffline = () => offline() || hostOffline();
  const draft = createMemo(() => JSON.stringify({kind:kind(),provider:provider(),repository:repository(),revision:revision(),paths:paths(),tag:tag(),subfolder:subfolder(),target:target(),offline:previewOffline()}));
  let generation=0;
  const invalidate = () => { generation++; setPreview(null); setConfirmation(null); };
  createEffect(on(draft, invalidate, {defer:true}));
  createEffect(() => { if (!props.work.connected()) invalidate(); });
  createEffect(on(() => props.draft(), chosen => {
    if (!chosen) return;
    const request = chosen.request;
    setKind(request.kind);
    if (request.kind === "catalog") setTarget(request.target);
    else {
      setProvider(request.provider); setRepository(request.repository); setRevision(request.revision);
      setPaths((request.paths ?? []).join("\n")); setTag(request.tag ?? ""); setSubfolder(request.subfolder ?? "");
    }
    invalidate();
    queueMicrotask(() => document.getElementById("acquisition-kind")?.focus());
  }));
  const request = () => kind() === "catalog" ? {kind:"catalog",target:target().trim()} : {
    kind:kind(),provider:provider(),repository:repository().trim(),revision:revision().trim(),
    ...(kind()==="quant" ? {tag:tag()} : {paths:paths().split(/\r?\n/).filter(path=>path!=="")}),
    subfolder:subfolder() || null,
  };
  const held = () => {
    if (kind()==="catalog") return !!recipe()?.payload_hold;
    const repo=repository().trim().toLowerCase(), key=provider()+":"+repo;
    return props.heldRepositories().some(value=>value.toLowerCase()===key) ||
      (provider()==="hugging_face" && catalog().some(row=>row.payload_hold && row.repository?.toLowerCase()===repo));
  };
  const valid = () => {
    const value=request();
    if (value.kind === "catalog") return !!value.target && textBytes(value.target)<=4096;
    return !!value.repository && !!value.revision && textBytes(value.repository)<=4096 &&
      textBytes(value.revision)<=4096 && textBytes(subfolder())<=4096 &&
      (value.kind==="quant" ? props.value.capabilities.acquisition_quant && /^[A-Za-z][A-Za-z0-9_]{0,31}$/.test(value.tag) :
        textBytes(paths())<=65536 && value.paths.length>0 && value.paths.length<=64);
  };
  const observed = () => {
    const selected=preview(), result=props.work.result();
    return selected && selected.draft===draft() && result?.id===selected.id &&
      result.state==="completed" && !result.cancel_requested &&
      result.acquisition?.kind==="pull_preview" ? result.acquisition : null;
  };
  const candidate = () => {
    if (!valid() || held()) return null;
    const input=request(), observation=observed();
    if (input.kind==="catalog") return input;
    if (observation?.value.kind==="resolved" && immutable(observation.value.revision))
      return {...input,revision:observation.value.revision};
    return immutable(input.revision) ? input : null;
  };
  const canPreview = () => props.work.ready() && valid() && !held() &&
    props.value.capabilities.acquisition_preview && (previewOffline() || props.value.capabilities.acquisition_online);
  const canAcquire = () => props.work.ready() && props.value.capabilities.acquisition_pull && !hostOffline() && !!candidate();
  const confirming = () => confirmation() && confirmation().draft===draft() &&
    (!confirmation().previewId || observed() && preview().id===confirmation().previewId);
  const beginPreview = async () => {
    const original=request(), snapshot=draft(), edit=generation, explicitlyOffline=previewOffline();
    setPreview(null); setConfirmation(null);
    const receipt=await props.work.dispatch({kind:"preview_acquisition",request:original,offline:explicitlyOffline});
    if (receipt && edit===generation && draft()===snapshot && props.work.connected()) setPreview({id:receipt.id,draft:snapshot,request:original});
  };
  return <section class="panel" aria-label="Attached acquisition">
    <div class="panel-title"><h2>Acquire on host</h2><span class="subtle">{hostOffline() ? "Host offline" : "Explicit consent"}</span></div>
    <p class="field-hint">Choose exact files, a supported GGUF filename tag, or an approved catalog recipe. Editing and selection only change this draft. The original host validates closure, payload holds, transfer limits and cache publication.</p>
    <Show when={!props.value.capabilities.acquisition_preview}><p class="field-hint">Preview is not granted. A complete immutable intent can still be reviewed when acquisition is granted.</p></Show>
    <label class="field-label" for="acquisition-kind">Selection</label>
    <select id="acquisition-kind" value={kind()} onChange={event=>setKind(event.currentTarget.value)}><option value="files">Exact repository files</option><Show when={props.value.capabilities.acquisition_quant}><option value="quant">GGUF filename tag</option></Show><option value="catalog">Catalog target</option></select>
    <Show when={kind()!=="catalog"} fallback={<>
      <label class="field-label" for="acquisition-target">Exact catalog target</label>
      <input id="acquisition-target" value={target()} onInput={event=>setTarget(event.currentTarget.value)} placeholder="Approved target slug"/>
      <Show when={recipe()}>{entry=><Facts items={[["Repository",entry().repository ?? "Not reported"],["Source status",entry().source_status],["Execution",entry().execution_status]]}/>}</Show>
      <p class="field-hint">The native host checks that this exact target has an approved immutable recipe. Catalog listing alone does not establish acquisition support.</p>
    </>}>
      <label class="field-label" for="acquisition-provider">Provider</label>
      <select id="acquisition-provider" value={provider()} onChange={event=>setProvider(event.currentTarget.value)}><option value="hugging_face">Hugging Face</option><option value="github">GitHub</option></select>
      <label class="field-label" for="acquisition-repository">Repository</label>
      <input id="acquisition-repository" value={repository()} onInput={event=>setRepository(event.currentTarget.value)} placeholder="organization/repository"/>
      <label class="field-label" for="acquisition-revision">Revision</label>
      <input id="acquisition-revision" value={revision()} onInput={event=>setRevision(event.currentTarget.value)} placeholder="Full 40-hex commit, or revision to preview"/>
      <Show when={kind()==="quant"} fallback={<>
        <label class="field-label" for="acquisition-paths">Exact relative files (one per line, up to 64)</label>
        <textarea id="acquisition-paths" rows="4" value={paths()} onInput={event=>setPaths(event.currentTarget.value)} placeholder={"config.json\nmodel.safetensors"}/>
      </>}>
        <label class="field-label" for="acquisition-tag">GGUF filename tag</label>
        <input id="acquisition-tag" value={tag()} onInput={event=>setTag(event.currentTarget.value)} placeholder="e.g. Q4_K_M" maxlength="32"/>
        <p class="field-hint">Select one matching file or complete split family. Ambiguous or missing matches fail; filenames do not prove model format or compatibility.</p>
      </Show>
      <label class="field-label" for="acquisition-subfolder">Subfolder (optional)</label>
      <input id="acquisition-subfolder" value={subfolder()} onInput={event=>setSubfolder(event.currentTarget.value)}/>
      <p class="field-hint">Acquisition requires a full immutable commit. A successful online preview can resolve a floating revision.</p>
    </Show>
    <label class="row"><input id="acquisition-offline" type="checkbox" checked={previewOffline()} disabled={hostOffline()} onChange={event=>setOffline(event.currentTarget.checked)}/> Preview using offline metadata only</label>
    <Show when={!previewOffline() && !props.value.capabilities.acquisition_online}><p class="field-hint">Online preview is not granted.</p></Show>
    <Show when={held()}><p class="notice">Payload hold — acquisition unavailable.</p></Show>
    <div class="form-actions">
      <button disabled={!canPreview()} onClick={beginPreview}>Preview acquisition</button>
      <button disabled={!canAcquire()} onClick={() => {
        const pinned=candidate();
        const derived=observed()?.value.kind==="resolved" && kind()!=="catalog";
        if (pinned) setConfirmation({request:JSON.parse(JSON.stringify(pinned)),draft:draft(),previewId:derived?preview().id:null});
      }}>Review acquisition</button>
    </div>
    <Show when={observed()}>{receipt=><div aria-label="Acquisition preview">
      <Facts items={[["Native operation",operationId(receipt().operation_id)],["Preview",receipt().value.kind],["Pinned revision",receipt().value.revision ?? "Unresolved"],["Files",receipt().value.file_count ?? "Recipe closure"],["Bytes",exactBytes(receipt().value.total_bytes)],["Maximum bytes",exactBytes(receipt().value.maximum_bytes)]]}/>
      <Show when={receipt().value.kind==="unresolved_offline"}><p class="notice">Offline preview is unresolved. Enter a full immutable commit to review an independent acquisition intent.</p></Show>
      <Show when={receipt().value.kind==="catalog"}><Facts items={[["Snapshot",receipt().value.snapshot],["Repository",receipt().value.repository ?? "Not reported"]]}/></Show>
      <Show when={receipt().value.kind==="resolved"}>
        <Show when={receipt().value.files != null} fallback={<p class="field-hint">Resolved file paths are withheld by host policy. Counts and byte limits remain the original observation.</p>}>
          <div class="field-label">Resolved closure</div><pre class="intent-preview">{receipt().value.files?.join("\n")}</pre>
        </Show>
      </Show>
      <div class="field-label">Original preview request</div><pre class="intent-preview">{JSON.stringify(preview().request,null,2)}</pre>
      <p class="field-hint">Preview is metadata only. Acquisition submits the complete pinned request independently and revalidates it.</p>
    </div>}</Show>
    <Show when={confirming()}>
      <div class="confirmation" role="group" aria-label="Confirm attached acquisition">
        <h3>Confirm exact host acquisition</h3>
        <pre class="intent-preview">{JSON.stringify(confirmation().request,null,2)}</pre>
        <p class="field-hint">This request may transfer and publish the resolved closure in the host cache. The host rechecks policy and the immutable revision.</p>
        <div class="form-actions">
          <button class="primary" disabled={!canAcquire() || !confirming()} onClick={() => {
            const exact=confirmation().request;
            setConfirmation(null); setPreview(null);
            props.work.dispatch({kind:"acquire",request:exact,consent:true});
          }}>Confirm acquisition</button>
          <button class="quiet" onClick={()=>setConfirmation(null)}>Cancel</button>
        </div>
      </div>
    </Show>
    <Show when={hostOffline()}><p class="field-hint">Host offline policy refuses acquisition.</p></Show>
    <p class="field-hint">Accepted work belongs to the native Service. Use the shared action cancellation control while it runs; browser reload does not replay it. Live transfer progress and pause/resume controls are unavailable here.</p>
  </section>;
}
