"use strict";

const TEST_WAIT_MS = 30;
const POLL_WAIT_MS = 250;
const pause = (duration = TEST_WAIT_MS) => new Promise((resolve) => setTimeout(resolve, duration));
const assert = (condition, message) => { if (!condition) throw new Error(message); };
const click = (selector) => document.querySelector(selector).click();
const key = (type, value, target = document.body) => target.dispatchEvent(new KeyboardEvent(type, {key: value, bubbles: true}));
const lastCommand = () => window.mockCalls.filter((call) => call.url === "/api/command").at(-1)?.body;
const serviceButton = (action, index) => document.querySelector(`[data-service="${action}"][data-index="${index}"]`);
const completed = (action, index) => serviceButton(action, index).classList.contains("service-completed");

// Virtual time advances timers but not CSS transitions, so computed colors would stay at their start value.
document.head.append(Object.assign(document.createElement("style"), {textContent: "*, *::before, *::after { transition: none !important; }"}));

async function waitFor(check, message) {
  const until = performance.now() + 2000;
  while (!check() && performance.now() < until) await pause();
  assert(check(), message);
}

async function checkWorkbench() {
  await pause(POLL_WAIT_MS);
  assert(document.querySelectorAll("#servo-list tr").length === window.mockState.joints.length, "one row per joint");
  const recent = window.mockState.recent_servo_mask;
  window.mockState.recent_servo_mask = 1;
  await pause(POLL_WAIT_MS);
  const rows = document.querySelector("#servo-list").rows;
  assert(!rows[0].cells[1].textContent.includes("离线") && rows[1].cells[1].textContent.includes("离线"),
    "a joint without recent feedback is labelled offline");
  window.mockState.recent_servo_mask = recent;
  assert(document.querySelector("#target-0").textContent === "—", "disarmed targets are inactive");
  assert(document.body.textContent.includes("mozi-chain-v5"), "diagnostic build identity visible");
  click("#export-status");
  await pause();
  const report = JSON.parse(await window.mockExport.text());
  assert(window.mockDownloaded, "download dispatched without writing mock files to Downloads");
  assert(window.mockCalls.some((call) => call.url === "/api/diagnostics"), "export requests full event history");
  assert(report.diagnostics.events[0].event === "chain_summary", "export retains recent chain events");
  assert(report.fault_events[0].event === "safety_fault", "export retains fault-time history");
  const imuReadout = document.querySelector("#imu-detail").textContent;
  assert(imuReadout.includes("m/s²") && imuReadout.includes("9.807"), "SI acceleration display");
  const overviewImu = document.querySelector("#overview-imu-detail");
  assert(overviewImu.closest(".panel").id === "overview" && overviewImu.getBoundingClientRect().height > 0, "sensors visible in overview");
  assert(overviewImu.textContent === imuReadout && imuReadout.includes("机体投影重力") && imuReadout.includes("rad/s"), "overview shares attitude, acceleration and gyro snapshot");
  window.mockState.policy_gyro_rad_s = [.123, .234, .345];
  window.mockState.body_gyro_rad_s = [-.456, -.567, -.678];
  await pause(POLL_WAIT_MS);
  assert(overviewImu.textContent.includes("零偏补偿后未滤波") && overviewImu.textContent.includes("0.123 / 0.234 / 0.345"), "bias-corrected source-policy gyro is shown without smoothing");
  assert(overviewImu.textContent.includes("滤波监测") && overviewImu.textContent.includes("-0.456 / -0.567 / -0.678"), "body gyro stays distinct from model input");
  assert(!overviewImu.textContent.includes("机体角速度 · 模型输入"), "body gyro is not mislabeled as the policy input");
  window.mockState.acceleration_ms2 = [1, 2, 9.5];
  await pause(POLL_WAIT_MS);
  assert(overviewImu.textContent.includes("1.000 / 2.000 / 9.500"), "overview sensor data updates");
  window.mockState.imu_sample_received = false;
  window.mockState.imu_sample_fresh = false;
  window.mockState.imu_ready = false;
  await pause(POLL_WAIT_MS);
  assert(overviewImu.textContent.includes("未收到采样") && overviewImu.textContent.includes("姿态初始化中"), "uninitialized sensor and attitude are not reported as valid");
  window.mockState.imu_sample_received = true;
  window.mockState.imu_sample_fresh = true;
  window.mockState.imu_ready = true;
  assert(document.documentElement.scrollWidth <= window.innerWidth, "mobile page must not overflow");
  click('[data-panel="control"]');
  await pause(POLL_WAIT_MS);
  assert(document.querySelector('[data-mode="walk"]').disabled, "walking requires neutral");
  click('[data-mode="neutral"]');
  await pause();
  window.mockState.walk_ready = false;
  window.mockState.walk_blockers = ["neutral_ramping"];
  window.mockState.neutral_remaining_s = 1;
  await pause(POLL_WAIT_MS);
  assert(document.querySelector("#target-0").textContent !== "—", "motion restores numeric target display");
  assert(document.querySelector('[data-mode="walk"]').disabled, "wait for neutral ramp");
  window.mockState.walk_blockers = ["attitude_limit"];
  window.mockState.neutral_remaining_s = 0;
  await pause(POLL_WAIT_MS);
  assert(!document.querySelector('[data-mode="walk"]').disabled, "neutral allows authoritative start request");
  click('[data-mode="walk"]');
  await pause();
  assert(window.mockState.mode === "neutral", "backend rejects unsafe walking");
  assert(document.querySelector("#notice").textContent.includes("attitude_limit"), "rejection is visible");
  window.mockState.walk_ready = true;
  window.mockState.walk_blockers = [];
  window.mockState.policies = [{name: "walk_slow", role: "velocity"}];
  await pause(POLL_WAIT_MS);
  const gaits = document.querySelector("#velocity-policy");
  assert([...gaits.options].map((o) => o.value).join(",") === ",walk_slow", "named gait beside default walk");
  assert(![...document.querySelector("#play-policy").options].some((o) => o.value === "walk_slow"), "gait excluded from playback");
  gaits.value = "walk_slow";
  click('[data-mode="walk"]');
  await pause();
  assert(window.mockState.mode === "walk" && window.mockState.active_velocity_policy === "walk_slow", "named gait mode API");
  assert(gaits.disabled && gaits.value === "walk_slow", "active gait visible");
  key("keydown", "w");
  await pause();
  assert(lastCommand().vx > 0, "forward input sent immediately");
  key("keydown", "a");
  await pause();
  assert(lastCommand().vx > 0 && lastCommand().vy > 0, "combined keys");
  key("keyup", "w");
  await pause();
  assert(lastCommand().vx === 0 && lastCommand().vy > 0, "independent key release");
  key("keyup", "a");
  await pause();
  assert(lastCommand().vy === 0, "release zeros input");
  window.mockDelayCommand = true;
  key("keydown", "w");
  await pause();
  key("keyup", "w");
  window.mockRelease();
  await pause();
  assert(lastCommand().vx === 0, "release must survive an in-flight command");
  const forward = document.querySelector('[data-axis="vx"][data-value="1"]');
  forward.setPointerCapture = () => {};
  forward.dispatchEvent(new PointerEvent("pointerdown", {pointerId: 1, pointerType: "touch", bubbles: true}));
  await pause();
  assert(lastCommand().vx > 0, "touch press moves");
  forward.dispatchEvent(new PointerEvent("pointercancel", {pointerId: 1, bubbles: true}));
  await pause();
  assert(lastCommand().vx === 0, "touch cancel stops");
  key("keydown", "w");
  await pause();
  window.dispatchEvent(new Event("blur"));
  await pause();
  assert(lastCommand().vx === 0, "blur stops input");
  window.mockState.walk_blockers = ["attitude_limit"];
  window.mockState.walk_ready = false;
  await waitFor(() => document.querySelector("#walk-hint").textContent.includes("姿态"), "visible attitude blocker");
  assert(forward.disabled, "blocked direction controls");
  key("keydown", "Escape", document.querySelector("#speed"));
  await pause();
  assert(window.mockState.mode === "disarmed", "Escape works in a form field");
  click('[data-panel="calibration"]');
  await pause();
  window.mockDelayStatus = true;
  click("#enter-cal");
  await pause();
  assert(window.mockCalls.some((call) => call.url === "/api/cal/heartbeat"), "renew before delayed status response");
  window.mockReleaseStatus();
  await pause();
  const heartbeatsBefore = window.mockCalls.length;
  window.mockHeartbeatTimeouts = 1;
  await waitFor(() => window.mockHeartbeatTimeouts === 0, "a calibration heartbeat times out");
  const heartbeatCalls = window.mockCalls.slice(heartbeatsBefore).filter((call) => call.url === "/api/cal/heartbeat");
  assert(heartbeatCalls.length >= 2, "a timed-out calibration heartbeat is resent at once");
  assert(!document.querySelector("#notice").textContent.includes("超时"), "a resent heartbeat shows no error");
  window.mockServiceAutoReply = false;
  click('[data-service="center"]');
  await pause();
  assert(!completed("center", 0), "submission alone is not completion");
  window.mockState.service_reply = {...window.mockState.service_pending, index: 1, error: 0};
  await pause(POLL_WAIT_MS);
  assert(!completed("center", 0) && !completed("center", 1), "mismatched reply cannot mark any joint");
  window.mockReplyService();
  await waitFor(() => completed("center", 0), "center acknowledgement rendered after status polling");
  assert(completed("center", 0) && !completed("zero", 0), "only acknowledged operation is marked");
  window.mockServiceAutoReply = true;
  assert(window.mockCalls.some((call) => call.url === "/api/servo" && call.body.action === "center"), "center service API");
  assert(window.mockState.mode === "calibrate", "center does not exit calibration");
  assert(document.querySelector("#target-0").textContent === "—", "calibration hides stale Linux motion target");
  assert(document.querySelector("#mcu-target-0").textContent === "—", "calibration hides stale MCU motion target");
  assert(document.querySelector("#target-0").title.includes("历史运动目标"), "historical target remains labeled in tooltip");
  assert(document.querySelector("#chart-value").textContent.includes("校准独立控制"), "chart does not treat calibration as motion tracking");
  assert(!document.querySelector("#target-line").getAttribute("points").trim(), "calibration clears stale target curve");
  document.querySelectorAll('[data-service="zero"]')[1].click();
  await pause();
  document.querySelectorAll('[data-service="center"]')[2].click();
  await pause(POLL_WAIT_MS);
  const operations = window.mockCalls.filter((call) => call.url === "/api/servo");
  assert(operations.length === 3, "three sequential operations in one session");
  assert(operations[1].body.index === 1 && operations[1].body.confirm === true, "zero retains explicit API intent");
  assert(operations[2].body.index === 2, "next joint selected");
  assert(window.mockState.mode === "calibrate", "sequential operations keep calibration active");
  assert(completed("center", 0) && completed("zero", 1) && completed("center", 2), "completion accumulates across joints");
  assert(serviceButton("zero", 1).textContent.includes("✓") && serviceButton("zero", 1).textContent.includes("已完成"), "completion is not conveyed by color alone");
  assert(getComputedStyle(serviceButton("zero", 1)).backgroundColor !== getComputedStyle(serviceButton("center", 2)).backgroundColor, "zero and center have distinct colors");
  serviceButton("read", 3).click();
  await pause();
  assert(!completed("read", 3) && !completed("zero", 3) && !completed("center", 3), "read does not mark calibration complete");
  window.mockServiceError = 2;
  serviceButton("zero", 3).click();
  await pause();
  // The MCU releases every held joint on any failure, so no hold may remain marked.
  assert(!completed("zero", 3) && !completed("zero", 1) && !completed("center", 0) && !completed("center", 2),
    "hardware failure clears every hold mark");
  window.mockServiceError = 0;
  serviceButton("center", 1).click();
  await pause();
  serviceButton("zero", 1).click();
  await pause();
  assert(completed("zero", 1) && completed("center", 1), "both operations on one joint are tracked independently");
  window.mockServiceError = 2;
  serviceButton("zero", 1).click();
  await pause();
  assert(!completed("zero", 1) && !completed("center", 1), "failed retry clears all holds");
  window.mockServiceError = 0;
  serviceButton("zero", 1).click();
  await pause();
  const group = document.querySelector("#joint-group");
  group.value = "20";
  group.dispatchEvent(new Event("change"));
  assert(document.querySelectorAll("#servo-list tr:not([hidden])").length === 6, "joint group filter");
  assert(completed("zero", 1), "filtering does not clear completion");
  await checkGains();
  assert(!completed("zero", 1), "a failed MCU probe still clears holds when the gain batch continues");
  await checkIdScan();
  click("#exit-cal");
  await pause();
  assert(!document.querySelector(".service-completed"), "explicit exit clears all completion colors");
  click("#enter-cal");
  await pause();
  assert(!document.querySelector(".service-completed"), "old reply cannot mark a new session");
  serviceButton("zero", 6).click();
  await pause();
  assert(completed("zero", 6), "new calibration session can record success");
  click('[data-panel="diagnostic"]');
  await pause();
  assert(window.mockState.mode === "disarmed", "leaving calibration disarms");
  assert(!document.querySelector(".service-completed"), "panel exit clears progress");
  window.mockDelayMode = true;
  click('[data-mode="neutral"]');
  await pause();
  click("#stop");
  await pause();
  window.mockReleaseMode();
  await pause();
  assert(window.mockState.mode === "disarmed", "late mode response must not undo emergency stop");
  click('[data-panel="calibration"]');
  await pause();
  click("#enter-cal");
  await pause();
  serviceButton("center", 6).click();
  await pause();
  assert(completed("center", 6), "progress exists before disconnect");
  window.mockFail = true;
  await waitFor(() => document.querySelector("#connection").textContent.includes("中断"), "disconnect is visible");
  assert(document.querySelector('[data-mode="neutral"]').disabled, "disconnect disables arming");
  assert(!document.querySelector(".service-completed"), "disconnect clears uncertain session progress");
  assert(overviewImu.textContent.includes("连接中断") && !overviewImu.textContent.includes("9.500"), "disconnect removes live sensor readout");
  window.mockFail = false;
  await waitFor(() => !document.querySelector("#connection").textContent.includes("中断"), "connection is restored");
  assert(!document.querySelector(".service-completed"), "reconnect cannot replay stale success");
  serviceButton("zero", 6).click();
  await pause();
  assert(completed("zero", 6), "success can be tracked after reconnect");
  window.mockState.mode = "disarmed";
  window.mockState.calibration_acknowledged = false;
  await pause(POLL_WAIT_MS);
  assert(!document.querySelector(".service-completed"), "server-side calibration exit clears progress");

  await checkCapture();
}

const gainCalls = (action) => window.mockCalls.filter((call) => call.url === "/api/servo" && call.body.action === action);
async function gainBatchDone() {
  for (let wait = 0; wait < 40 && !document.querySelector("#gain-batch-result").textContent.includes("完成"); ++wait) await pause(POLL_WAIT_MS);
  assert(document.querySelector("#gain-batch-result").textContent.includes("完成"), "gain batch finished");
  await pause(POLL_WAIT_MS);
}

async function checkGains() {
  // Group "20" (right leg, joint indices 6-11) is still selected.
  assert(document.querySelector("#gains-6").textContent === "未读取", "gains start unknown");
  document.querySelector("#gain-kd").value = "";
  serviceButton("gains_write", 6).click();
  await pause();
  assert(gainCalls("gains_write").length === 0, "blank Kd needs a prior read; nothing is written");
  click("#gain-read-group");
  await gainBatchDone();
  assert(gainCalls("gains_read").length === 6, "group read covers only visible joints");
  assert(document.querySelector("#gains-6").textContent === "32/30 · 32/30", "EEPROM and RAM pairs shown");
  assert(document.querySelector("#gains-6").classList.contains("gain-warn"), "P differing from the expected value is flagged");
  document.querySelector("#gain-kp").value = "5";
  window.mockServiceAutoReply = false;
  click("#gain-write-group");
  await waitFor(() => window.mockState.service_pending?.operation === 4, "first group write is pending");
  await pause(3100);  // Beyond the old 2.5 s batch cutoff.
  assert(gainCalls("gains_write").length === 1, "a delayed gain reply never resubmits or advances the batch");
  const online = window.mockState.recent_servo_mask;
  window.mockState.recent_servo_mask &= ~(1 << 7);
  window.mockState.servo_gains[7] = {known: false};  // Offline + blank Kd must not abort the remaining group.
  window.mockReplyService();
  await waitFor(() => window.mockState.service_pending?.index === 8, "joint that went offline is skipped");
  assert(completed("zero", 1), "a normal write and local offline skip preserve other joints' holds");
  window.mockServiceAutoReply = true;
  window.mockReplyService(6);  // Dropped between the presence check and MCU pre-write probe.
  await gainBatchDone();
  const writes = gainCalls("gains_write");
  assert(writes.map((call) => call.body.index).join() === "6,8,9,10,11" &&
    writes.every((call) => call.body.kp === 5 && call.body.kd === 30 && call.body.confirm === true),
    "blank Kd keeps each joint's read D; writes are confirmed");
  assert(document.querySelector("#gains-6").textContent === "5/30 · 5/30" &&
    !document.querySelector("#gains-6").classList.contains("gain-warn"), "written gains shown without warning");
  assert(document.querySelector("#gain-batch-result").textContent.includes("2 个离线跳过"), "both offline skips are reported");
  window.mockState.recent_servo_mask &= ~(1 << 8);
  await pause(POLL_WAIT_MS);
  click("#gain-write-group");
  await gainBatchDone();
  assert(gainCalls("gains_write").length === 5, "matching gains are skipped, never rewritten");
  assert(document.querySelector("#gain-batch-result").textContent.includes("跳过"), "skips are reported");
  window.mockState.recent_servo_mask = online;
  window.mockGains[7] = [5, 30, 32, 30];
  serviceButton("gains_read", 7).click();
  await pause();
  assert(document.querySelector("#gains-7").classList.contains("gain-bad"), "EEPROM/RAM mismatch is flagged");
}

async function checkIdScan() {
  const write = document.querySelector("#id-write");
  assert(write.disabled, "an ID write needs a scanned servo");
  const mask = window.mockState.mask;
  window.mockState.mask = mask & ~1;  // Joint 0's servo was replaced: its ID is free.
  click("#id-scan");
  await pause(POLL_WAIT_MS);
  assert(window.mockCalls.some((call) => call.url === "/api/servo/scan"), "scan API");
  const options = [...document.querySelectorAll("#id-source option")];
  assert(options.length === 4, "placeholder plus every scanned servo");
  assert(options[1].disabled && options[1].textContent.includes("重复"), "a shared ID is listed but cannot be chosen");
  assert(!options[2].disabled && options[2].textContent.includes("#2") && options[2].textContent.includes("位置 100"),
    "a single new servo is selectable, numbered, with its position");
  assert(options[2].textContent.includes("舵机报错") && options[2].textContent.includes("编码器异常") &&
    options[2].textContent.includes("过载"), "a scan error lists the decoded servo status bits");
  assert(!options[3].disabled && options[3].textContent.includes("在线"),
    "an online joint's own ID (a wrong earlier write) can be chosen again");
  assert(document.querySelector("#id-joint option[value='1']").disabled &&
    !document.querySelector("#id-joint option[value='0']").disabled, "only free target joints can be chosen");
  assert(document.querySelector("#id-result").textContent.includes("重复"), "the summary reports duplicate IDs");
  const source = document.querySelector("#id-source");
  source.value = "2";
  source.dispatchEvent(new Event("change"));
  assert(!write.disabled, "choosing a scanned servo enables the write");
  const writes = () => window.mockCalls.filter((call) => call.body?.action === "set_id");
  write.click();
  const start = window.mockCalls.length;
  await waitFor(() => window.mockCalls.slice(start).some((call) => call.url === "/api/cal/heartbeat"),
    "calibration heartbeat continues during ID confirmation");
  assert(document.querySelector("#id-confirm").open && !writes().length, "confirmation has not submitted a write");
  click("#id-confirm [value=cancel]");
  await pause();
  assert(!writes().length, "cancel leaves EEPROM untouched");
  write.click();
  click("#id-confirm [value=write]");
  await waitFor(() => writes().length === 1, "confirmed ID write is submitted once");
  assert(writes()[0].body.source_id === 2 && writes()[0].body.index === 0, "confirmed source and target");
  const readDetail = serviceReplyText({operation: 2, index: 0, error: 7, value: 0x22, sequence: 42});
  const writeDetail = serviceReplyText({operation: 7, index: 0, source_id: 2, error: 7, value: 0x22, sequence: 43});
  assert(readDetail.includes("读取") && readDetail.includes("0x22") && readDetail.includes("编码器异常") &&
    readDetail.includes("过载"), "read failure shows the decoded raw servo status");
  assert(writeDetail.includes("改 ID 2") && writeDetail.includes("0x22") && writeDetail.includes("过载"),
    "ID write failure names the source and shows the decoded raw servo status");
  window.mockState.held_joints = [];  // Reset requires every calibration hold to be released first.
  await pause(POLL_WAIT_MS);
  const resets = () => window.mockCalls.filter((call) => call.body?.action === "reset");
  const reset = document.querySelector("#id-reset");
  assert(!reset.disabled, "a freshly scanned, unheld servo can be reset");
  reset.click();
  assert(document.querySelector("#id-reset-confirm").open && !resets().length,
    "reset asks for a second confirmation");
  click("#id-reset-confirm [value=cancel]");
  await pause();
  assert(!resets().length, "cancel leaves the reset unsent");
  reset.click();
  click("#id-reset-confirm [value=reset]");
  await waitFor(() => resets().length === 1, "confirmed reset is submitted once");
  assert(resets()[0].body.source_id === 2 && resets()[0].body.index === 0 && resets()[0].body.confirm === true,
    "confirmed reset carries its source and explicit confirmation");
  const resetIndex = window.mockCalls.indexOf(resets()[0]);
  await waitFor(() => window.mockCalls.slice(resetIndex + 1).some((call) => call.url === "/api/servo/scan"),
    "a successful reset starts a fresh read-only scan");
  window.mockState.mask = mask;
  await pause(POLL_WAIT_MS);
}

async function checkCapture() {
  const toggle = document.querySelector("#capture-enabled");
  assert(!toggle.checked, "capture is off until the operator opts in");
  assert(document.querySelector("#capture-download").disabled, "nothing to download before a session");
  assert(!window.mockCalls.some((call) => call.url === "/api/capture"), "no capture request without a click");
  document.querySelector("#capture-profile").value = "full";
  document.querySelector("#capture-duration").value = "30";
  toggle.click();
  await pause(POLL_WAIT_MS);
  const started = window.mockCalls.filter((call) => call.url === "/api/capture").at(-1).body;
  assert(started.enabled === true && started.profile === "full" && started.duration_s === 30, "capture request carries the chosen profile and duration");
  assert(toggle.checked, "recording state is reflected back");
  assert(document.querySelector("#capture-profile").disabled, "profile is fixed while recording");
  assert(document.querySelector("#capture-detail").textContent.includes("采集中"), "recording state is visible");
  toggle.click();
  await pause(POLL_WAIT_MS);
  assert(window.mockCalls.filter((call) => call.url === "/api/capture").at(-1).body.enabled === false, "toggling off stops the session");
  assert(!toggle.checked, "stopped capture is not shown as recording");
  const detail = document.querySelector("#capture-detail").textContent;
  assert(detail.includes("已完成") && detail.includes("手动停止"), "completion and stop reason are reported");
  const download = document.querySelector("#capture-download");
  assert(!download.disabled, "finished session can be downloaded");
  download.click();
  await pause();
  assert(window.mockCaptureDownloaded === "mozi-capture-mocksession.jsonl", "download names the recorded session");
}

checkWorkbench().then(() => { document.body.dataset.testResult = "passed"; }).catch((error) => {
  document.body.dataset.testResult = "failed";
  const result = document.createElement("pre");
  result.id = "test-error";
  result.textContent = error.stack;
  document.body.append(result);
});
