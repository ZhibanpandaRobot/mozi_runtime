"use strict";

window.mockCalls = [];
window.mockFail = false;
window.mockDelayCommand = false;
window.mockRelease = null;
window.mockDelayMode = false;
window.mockReleaseMode = null;
window.confirm = () => { throw new Error("Blocking confirmation interrupts calibration heartbeat"); };
window.mockDelayStatus = false;
window.mockHeartbeatTimeouts = 0;  // Next N /api/cal/heartbeat calls fail like an aborted slow request.
window.mockReleaseStatus = null;
window.mockServiceSequence = 0;
window.mockServiceAutoReply = true;
window.mockServiceError = 0;
window.mockExport = null;
window.mockDownloaded = false;
const anchorClick = HTMLAnchorElement.prototype.click;
HTMLAnchorElement.prototype.click = function () {
  // Inspect the export without writing mock diagnostics to the user's Downloads.
  if (this.download === "mozi-diagnostics.json") window.mockDownloaded = true;
  else if (this.download?.startsWith("mozi-capture-")) window.mockCaptureDownloaded = this.download;
  else anchorClick.call(this);
};
const createObjectURL = URL.createObjectURL.bind(URL);
URL.createObjectURL = (blob) => {
  window.mockExport = blob;
  return createObjectURL(blob);
};
// Fake servo gains per joint index: [EEPROM P, EEPROM D, RAM P, RAM D].
window.mockGains = {};
window.mockReplyService = (error = window.mockServiceError) => {
  const pending = window.mockState.service_pending;
  const reply = {...pending, error, value: 2048};
  // Mirror runtime held_joints: hold operations add, release / gain write remove, any error clears.
  const held = new Set(window.mockState.held_joints || []);
  if (error) held.clear();
  else if ([0, 1, 5].includes(pending.operation)) held.add(pending.index);
  else if ([4, 6, 7].includes(pending.operation)) held.delete(pending.index);
  window.mockState.held_joints = [...held].sort((a, b) => a - b);
  if (pending.operation === 3 || pending.operation === 4) {
    if (!error && pending.operation === 4) window.mockGains[pending.index] = [pending.kp, pending.kd, pending.kp, pending.kd];
    const [p, d, liveP, liveD] = window.mockGains[pending.index] || [32, 30, 32, 30];
    reply.value = p | d << 8 | liveP << 16 | liveD << 24;
    reply.gains = {eeprom_p: p, eeprom_d: d, live_p: liveP, live_d: liveD};
    window.mockState.servo_gains[pending.index] = error ? {known: false, eeprom_writes: 0} :
      {...reply.gains, age_s: 0, known: true, eeprom_writes: 0};
  }
  if (pending.operation === 9) reply.value = pending.source_id;
  delete reply.kp;
  delete reply.kd;
  window.mockState.service_reply = reply;
  window.mockState.service_pending = null;
  if (!error && pending.operation === 9) window.mockState.servo_scan = null;
};
window.fetch = async (url, options = {}) => {
  const body = options.body ? JSON.parse(options.body) : null;
  window.mockCalls.push({url, body});
  if (window.mockFail) throw new Error("测试连接中断");
  if (url === "/api/cal/heartbeat" && window.mockHeartbeatTimeouts > 0) {
    window.mockHeartbeatTimeouts -= 1;
    throw new DOMException("The operation timed out.", "TimeoutError");
  }
  if (url === "/api/capture") {
    if (body.enabled) {
      window.mockState.capture = {...window.mockState.capture, enabled: true, state: "recording",
        session_id: "mocksession", profile: body.profile, remaining_s: body.duration_s,
        download_ready: false, reason: ""};
    } else {
      window.mockState.capture = {...window.mockState.capture, enabled: false, state: "complete",
        remaining_s: 0, download_ready: true, reason: "user", written: 12, bytes: 3456};
    }
    return {ok: true, json: async () => structuredClone(window.mockState.capture)};
  }
  if (url === "/api/diagnostics") {
    return {ok: true, json: async () => ({...structuredClone(window.mockState),
      fault_events: [{event: "safety_fault"}],
      diagnostics: {...window.mockState.diagnostics, events: [{event: "chain_summary"}]}})};
  }
  if (url === "/api/status" && window.mockDelayStatus) {
    window.mockDelayStatus = false;
    await new Promise((resolve) => { window.mockReleaseStatus = resolve; });
  }
  if (url === "/api/mode") {
    if (window.mockDelayMode && body.mode !== "disarmed") {
      window.mockDelayMode = false;
      await new Promise((resolve) => { window.mockReleaseMode = resolve; });
    }
    if (body.mode === "walk" && !window.mockState.walk_ready) {
      return {ok: false, json: async () => ({detail: "Walking blocked: attitude_limit"})};
    }
    window.mockState.mode = body.mode;
    window.mockState.active_velocity_policy = body.mode === "walk" ? body.policy || null : null;
    window.mockState.enabled = ["neutral", "walk", "hold", "play"].includes(body.mode);
    window.mockState.walk_ready = window.mockState.enabled;
    window.mockState.walk_blockers = window.mockState.enabled ? [] : ["enter_neutral"];
    window.mockState.calibration_acknowledged = body.mode === "calibrate";
    return {ok: true, json: async () => ({mode: body.mode})};
  }
  if (url === "/api/command" && window.mockDelayCommand) {
    window.mockDelayCommand = false;
    await new Promise((resolve) => { window.mockRelease = resolve; });
  }
  if (url === "/api/servo/scan") {
    // A finished scan: ID 1 shared by two new servos, ID 2 one new servo, and joint 1 at its own ID.
    const entry = (id, position, extra = {}) => ({id, position, shared: false, unstable: false, device_error: false,
      joint: null, joint_index: null, ...extra});
    window.mockState.servo_scan = {state: "done", next_id: 254, max_id: 253, error: 0, found: [
      entry(1, 2048, {shared: true}), entry(2, 100, {device_error: true, status: 0x22}),
      entry(window.mockState.ids[1], 1000, {joint: window.mockState.joints[1], joint_index: 1})]};
    return {ok: true, json: async () => ({sequence: ++window.mockServiceSequence, pending: true})};
  }
  if (url === "/api/servo") {
    const operations = {zero: 0, center: 1, read: 2, gains_read: 3, gains_write: 4, enable: 5, release: 6, set_id: 7,
      reset: 9};
    const sequence = ++window.mockServiceSequence;
    window.mockState.service_reply = null;
    window.mockState.service_pending = {sequence, operation: operations[body.action], index: body.index,
      ...(body.action === "gains_write" ? {kp: body.kp, kd: body.kd} : {}),
      ...(["set_id", "reset"].includes(body.action) ? {source_id: body.source_id} : {})};
    if (window.mockServiceAutoReply) window.mockReplyService();
    return {ok: true, json: async () => ({sequence, pending: true})};
  }
  return {ok: true, json: async () => url === "/api/status" ? structuredClone(window.mockState) : {sequence: 1}};
};
