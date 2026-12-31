"use strict";

// Browser cadence stays below the independent runtime command/calibration leases.
const STATUS_POLL_MS = 200;
const HEARTBEAT_MS = 80;
const API_TIMEOUT_MS = 1500;
// Keep renewals and the stale-display cutoff conservative even when the runtime grants a longer torque-off lease.
const CALIBRATION_HEARTBEAT_TIMEOUT_MS = 700;
const CALIBRATION_STATUS_MAX_AGE_MS = 1500;
const STATUS_MAX_AGE_MS = 600;
// While walking / playing, poll status at 1 Hz (each /api/status costs ~12 ms of Python on the board and
// at 5 Hz it stalled the feedback receive path every 200 ms) and accept status up to 2.5 s old for the UI checks.
// Motion commands still go out every HEARTBEAT_MS; the runtime and MCU leases are unchanged.
const STATUS_POLL_MOTION_MS = 1000;
const STATUS_MAX_AGE_MOTION_MS = 2500;
const STATUS_AB_MOTION = new URLSearchParams(window.location.search).get("status_ab") === "motion";
const inMotionMode = () => ["walk", "play"].includes(state?.mode);
const statusMaxAge = () => (inMotionMode() ? STATUS_MAX_AGE_MOTION_MS : STATUS_MAX_AGE_MS);
const ERROR_DISPLAY_MS = 5000;
const ANGLE_DECIMALS = 3;
const PERCENT_SCALE = 100;
const ID_GROUP_SIZE = 10;
const CHART_SAMPLES = 60;
const CHART_WIDTH = 600;
const CHART_HEIGHT = 180;
const CHART_PADDING = 15;
const CHART_MIN_SPAN_RAD = 0.1;
const SECONDS_DECIMALS = 1;         // Durations shown in s.
const DEGREE_DECIMALS = 1;          // Joint-test displacement shown in degrees.
const OFFSET_RAD_DECIMALS = 2;      // Joint-test offsets shown in rad.
const DEGREES_PER_HALF_TURN = 180;  // rad -> deg: value * DEGREES_PER_HALF_TURN / Math.PI.
const JOINT_TEST_POLL_MS = 300;     // Joint-test panel refresh while it is visible.
// Fallback gain ranges until the runtime reports servo_gain_limits (constants.py SERVO_GAIN_KP_RANGE / KD_RANGE).
const GAIN_KP_RANGE_FALLBACK = [1, 255];
const GAIN_KD_RANGE_FALLBACK = [0, 255];
// Default forward command: 0.1 m/s with runtime VX_MAX = 0.5 m/s (constants.py; normalized slider value 1/5).
const DEFAULT_FORWARD_MPS = 0.1;
const DEFAULT_SPEED_VX_MAX_MPS = 0.5;
const AXES = ["vx", "vy", "vtheta"];
const MODE_NAMES = {disarmed: "已卸力", neutral: "默认姿态", walk: "速度控制", hold: "姿态保持", calibrate: "校准模式", play: "动作播放"};
const MOTION_MODES = ["neutral", "walk", "hold", "play"];
const PLAY_STAGES = {approach: "过渡到起始姿态", settle: "起始姿态稳定中", running: "策略播放中", finished: "播放结束"};
const PLAY_END_REASONS = {completed: "播放完成，保持最后姿态", mode_hold: "手动停止并保持", mode_neutral: "切回默认姿态",
  disarmed: "已卸力", attitude_limit: "倾倒超时中止，保持安全姿态"};
const PLAY_VERDICTS = {ok: "✓ 稳定", warn: "⚠ 注意", fail: "✗ 异常 / 倾倒中止"};
const POLICY_API_TIMEOUT_MS = 15000;
const POLICY_NAMES = {inactive: "策略未启动", starting: "策略启动中", running: "策略运行中", blocked: "策略被保护阻塞"};
// Operation numbers match the existing MCU service protocol; read is not a calibration.
// enable / release: single-joint torque on (hold the present position) / off, calibration mode only.
// set_id: rewrite the bus ID of the servo answering at source_id to the joint's configured ID (toolbar, not a row button).
// scan (8): read-only bus scan driven by the runtime (POST /api/servo/scan), results in state.servo_scan.
const SERVICE_OPERATIONS = {zero: 0, center: 1, read: 2, gains_read: 3, gains_write: 4, enable: 5, release: 6, set_id: 7,
  reset: 9};
const SCAN_OPERATION = 8;
const SCAN_STATES = {running: "扫描中", done: "扫描完成", failed: "扫描失败", cancelled: "扫描已取消"};
const SERVICE_LABELS = {enable: "使能", release: "卸力", read: "读取", center: "中位保持", zero: "标零",
  gains_read: "读增益", gains_write: "写增益"};
// Only these leave the joint torqued; a gain write or a release frees its joint.
const HOLD_ACTIONS = new Set(["center", "zero", "enable"]);
const RELEASE_ACTIONS = new Set(["release", "gains_write", "set_id"]);
// Actions whose buttons show no "done" mark: the torque column (server held_joints) is the state.
const STATELESS_ACTIONS = new Set(["enable", "release", "read", "gains_read"]);
const SERVICE_TITLES = {
  enable: "单关节使能：在当前位置上力矩保持（不移动），直到卸力、退出校准或任一操作失败",
  release: "单关节卸力：只关闭该关节力矩，其他已保持的关节不受影响",
  gains_write: "按上方 Kp/Kd 写入该关节 EEPROM 与 RAM；会释放该关节力矩",
  gains_read: "读取该关节 EEPROM 与 RAM 的 P/D，不改变力矩",
};
const GAIN_ACTIONS = new Set(["gains_read", "gains_write"]);
const GAIN_REPLY_TIMEOUT_MS = 2500;
const GAIN_WRITE_REPLY_TIMEOUT_MS = 6500;  // Runtime allows 5 s; leave time for the next status response.
const IMU_DETAIL_IDS = ["overview-imu-detail", "imu-detail"];
const CAPTURE_STATES = {draining_mcu: "正在排空 MCU 延迟事件", idle: "未开始", recording: "采集中", draining: "写入剩余记录", complete: "已完成", failed: "写入失败"};
const CAPTURE_REASONS = {user: "手动停止", duration_limit: "达到时长上限", byte_limit: "达到字节上限", writer_error: "写入错误"};
const SERVICE_ERRORS = {
  2: "通信或寄存器回读失败", 4: "标零后位置不在中位容差内", 5: "校准期间主机失联",
  6: "操作前舵机通信探测失败", 7: "卸力寄存器回读失败", 8: "中位目标回读失败",
  9: "使能扭矩回读失败", 10: "标零后位置读取失败",
  11: "增益寄存器读取失败", 12: "EEPROM 解锁失败（未写入）", 13: "EEPROM 重新上锁失败", 14: "增益写入后回读不一致",
  15: "目标 ID 已被总线上另一个舵机占用（未写入）", 16: "改 ID 前 EEPROM 解锁失败（未写入）", 17: "改 ID 后 EEPROM 重新上锁失败",
  18: "改 ID 后在新 ID 上回读不一致",
  20: "写位置偏移前 EEPROM 解锁失败（未写入）",
  21: "写位置偏移后 EEPROM 重新上锁失败", 22: "写位置偏移后偏移或位置回读不一致",
  23: "关节超出编码器范围（0–4095），不能保持当前位置上力，请先标零或回中",
  24: "多个舵机共用这个源 ID，无法单独改写（未写入）；请只保留一个舵机在总线上",
  26: "MCU 故障中止（如被保持关节反馈丢失），已释放全部关节；请在链路诊断查看原因并检查硬件后重新进入校准",
  27: "标零验证超时：间隔 1 秒重写 3 次后，位置仍超出零位 ±0.05 rad，未开启力矩",
  28: "读数与零位差了整圈（舵机还记着上电后转过的圈数），未上力；标零时零位已写入。请给舵机断电再上电后重新读取，仍差整圈再标零一次",
  29: "仍有保持力矩的关节，请先退出校准并卸力后再尝试复位舵机",
};
const SERVO_STATUS_NAMES = [[1, "电压异常"], [2, "编码器异常"], [4, "过温"], [8, "过流"], [32, "过载"]];
const SERVO_STATUS_KNOWN = SERVO_STATUS_NAMES.reduce((mask, [bit]) => mask | bit, 0);
const SERVICE_STATUS_DETAIL_ERRORS = new Set([2, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 20, 21, 22]);

function servoStatusText(status) {
  const parts = SERVO_STATUS_NAMES.filter(([bit]) => status & bit).map(([, label]) => label);
  const unknown = status & ~SERVO_STATUS_KNOWN;
  if (unknown) parts.push(`未知位 0x${unknown.toString(16)}`);
  return parts.length ? parts.join("、") : "无";
}

function serviceReplyText(reply) {
  const name = state.joints[reply.index] || "关节";
  const targetId = state.ids[reply.index];
  const sourceId = reply.source_id ?? reply.value;
  const subject = {
    [SERVICE_OPERATIONS.set_id]: `改 ID ${reply.source_id ?? "?"} → ${name}（ID ${targetId}）`,
    [SERVICE_OPERATIONS.reset]: `复位舵机 ID ${sourceId}`,
    [SERVICE_OPERATIONS.read]: `读取 ${name}（ID ${targetId}）`,
    [SERVICE_OPERATIONS.gains_read]: `读取 ${name} 增益`,
    [SERVICE_OPERATIONS.gains_write]: `写入 ${name} 增益`,
    [SERVICE_OPERATIONS.zero]: `ID ${targetId} 标零`,
    [SERVICE_OPERATIONS.center]: `${name} 中位保持`,
    [SERVICE_OPERATIONS.enable]: `${name} 使能`,
    [SERVICE_OPERATIONS.release]: `${name} 卸力`,
    [SCAN_OPERATION]: "扫描总线",
  }[reply.operation] || "操作";
  if (!reply.error) {
    if (reply.operation === SERVICE_OPERATIONS.reset) {
      return `${subject}（操作 ${reply.sequence}）已发送恢复出厂指令；舵机可能回到默认 ID/波特率，请重新扫描总线确认。`;
    }
    if (reply.operation === SERVICE_OPERATIONS.set_id) {
      return `${subject} 已由硬件确认（操作 ${reply.sequence}，新 ID ${reply.value}）；请重新扫描确认。`;
    }
    if (reply.operation === SERVICE_OPERATIONS.zero) {
      return `${subject} 已由硬件确认（操作 ${reply.sequence}，零位目标 raw ${reply.value}）；当前${state.held_joints?.includes(reply.index) ? "保持力矩" : "已卸力"}。`;
    }
    if (reply.gains) {
      return `${subject} 已由硬件确认（操作 ${reply.sequence}）：${name} EEPROM P/D ${reply.gains.eeprom_p}/${reply.gains.eeprom_d}，RAM P/D ${reply.gains.live_p}/${reply.gains.live_d}。`;
    }
    return `${subject} 已由硬件确认（操作 ${reply.sequence}，返回值 ${reply.value}）；可继续选择关节操作。`;
  }
  let message = `${subject}（操作 ${reply.sequence}）被硬件拒绝，错误码 ${reply.error}：${SERVICE_ERRORS[reply.error] || "未知错误"}。`;
  if (SERVICE_STATUS_DETAIL_ERRORS.has(reply.error)) {
    const status = reply.value & 0xff;
    message += status
      ? ` 舵机状态 0x${status.toString(16).padStart(2, "0")}：${servoStatusText(status)}。`
      : " 未收到舵机错误状态位（可能无应答或回读不一致）。";
  } else if (reply.error === 18) {
    message += ` 新 ID 上读回的 ID 为 ${reply.value}，目标为 ${targetId}。`;
  } else if ([23, 27, 28].includes(reply.error)) {
    message += ` 当前/最后读数 raw ${reply.value}。`;
  }
  return message + " 请检查后手动重试。";
}
// Valid Feetech bus IDs for the ID write (constants.py SERVO_MAX_DEVICE_ID; 254 is broadcast).
const SERVO_ID_RANGE = [0, 253];
const BLOCKERS = {
  no_feedback: "等待 MCU 反馈", feedback_stale: "MCU 反馈超时", joints_offline: "关节不全在线",
  joints_out_of_range: "有关节超出编码器范围，请在「校准」页给它标零",
  bridge_not_ready: "桥接未就绪", imu_not_ready: "IMU 采样未就绪", mcu_fault: "MCU 安全故障",
  preflight_incomplete: "舵机硬件预检未通过", imu_stale: "IMU 数据超时", fusion_initializing: "IMU 姿态初始化中",
  enter_neutral: "请先进入默认姿态", neutral_ramping: "默认姿态渐变尚未完成",
  mcu_not_enabled: "等待 MCU 使能确认", attitude_limit: "姿态超出原策略阈值；行走中保留上次目标，不返回默认姿态",
  policy_inference_timeout: "策略推理超过安全期限", getting_up: "起身中：速度指令置 0，站稳后自动恢复", no_policy: "未加载任何动作策略",
};
const KEY_BINDINGS = {w: ["vx", 1], s: ["vx", -1], a: ["vy", 1], d: ["vy", -1], q: ["vtheta", 1], e: ["vtheta", -1]};
const element = (id) => document.getElementById(id);
const text = (id, value) => { element(id).textContent = value; };
const angle = (value) => Number.isFinite(value) ? value.toFixed(ANGLE_DECIMALS) : "—";
const reasons = (values = []) => values.map((value) => BLOCKERS[value] || value).join("；");
let state = null;
let receivedAt = -Infinity;
let updating = false;
let sending = false;
let calibrationSending = false;
let sendPending = false;
let modeBusy = false;
let emergencyPending = false;
let serviceBusy = false;
let gainBatch = false;
let captureBusy = false;
let policyBusy = false;
let tableBuilt = false;
let errorMessage = "";
let errorUntil = 0;
let history = [];
// Browser-session progress only: never infer completion from HTTP submission or position.
const completedServices = new Set();
let trackedService = null;
let calibrationGeneration = 0;
// Track each held key/pointer independently, so releasing one does not cancel another.
const heldInputs = new Map();

async function api(path, body, timeout = API_TIMEOUT_MS) {
  let response;
  try {
    response = await fetch(`/api/${path}`, {
      method: body === undefined ? "GET" : "POST",
      headers: {"Content-Type": "application/json"},
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(timeout), cache: "no-store",
    });
  } catch (error) {
    // The browser's own texts ("signal timed out", "Failed to fetch") do not say what happened.
    const message = error.name === "TimeoutError" ? `网络超时：板子 ${timeout} ms 内没有响应（${path}），请检查 Wi-Fi 连接`
      : error.name === "TypeError" ? `无法连接板子（${path}），请检查 Wi-Fi 连接` : null;
    if (!message) throw error;
    throw Object.assign(new Error(message), {name: error.name});
  }
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `请求失败 (${response.status})`);
  return data;
}

function showError(error) {
  errorMessage = error.message;
  errorUntil = performance.now() + ERROR_DISPLAY_MS;
  text("notice", errorMessage);
  element("notice").classList.add("error");
}

function canMove() {
  return !!state && performance.now() - receivedAt <= statusMaxAge() &&
    state.mode === "walk" && state.walk_ready && !modeBusy && !document.hidden && !element("control").hidden;
}

function clearInput(send = true) {
  heldInputs.clear();
  document.querySelectorAll("[data-axis]").forEach((button) => button.classList.remove("pressed"));
  if (send) heartbeat();
}

function commandBody() {
  const velocity = Object.fromEntries(AXES.map((axis) => [axis, 0]));
  if (canMove()) {
    for (const [axis, value] of heldInputs.values()) {
      velocity[axis] += value;
    }
  }
  const scale = Number(element("speed").value);
  for (const axis of AXES) velocity[axis] = Math.max(-1, Math.min(1, velocity[axis])) * scale;
  return velocity;
}

function speedLabel() {
  const value = Number(element("speed").value);
  const percent = `${Math.round(value * PERCENT_SCALE)}%`;
  return percent;
}

// Coalesce changes while a request is in flight, then send the newest input immediately.
// In particular a release is not lost behind a slow nonzero command response.
async function heartbeat() {
  // Calibration has its own request lane: an old motion request cannot starve its lease.
  if (state?.mode === "calibrate") {
    await calibrationHeartbeat();
    return;
  }
  sendPending = true;
  if (sending) return;
  sending = true;
  try {
    while (sendPending) {
      sendPending = false;
      if (!state || document.hidden || modeBusy || performance.now() - receivedAt > statusMaxAge()) break;
      if (["neutral", "walk"].includes(state.mode)) await api("command", commandBody());
    }
  } catch (error) {
    clearInput(false);
    showError(error);
  } finally { sending = false; }
}

async function calibrationHeartbeat() {
  // Service/HTTP replies never suspend the visible session's watchdog renewal.
  if (calibrationSending || state?.mode !== "calibrate" || document.hidden ||
      element("calibration").hidden || performance.now() - receivedAt > CALIBRATION_STATUS_MAX_AGE_MS) return;
  calibrationSending = true;
  try {
    try { await api("cal/heartbeat", {}, CALIBRATION_HEARTBEAT_TIMEOUT_MS); }
    catch (error) {
      // A slow link (Wi-Fi jitter) timed this renewal out: resend once now, still inside the runtime lease.
      if (error.name !== "TimeoutError" || state?.mode !== "calibrate" || document.hidden) throw error;
      await api("cal/heartbeat", {}, CALIBRATION_HEARTBEAT_TIMEOUT_MS);
    }
  } catch (error) { showError(error); }
  finally { calibrationSending = false; }
}

async function setMode(mode, extra = {}) {
  if (modeBusy) {
    if (mode === "disarmed") {
      // Stop now, then repeat after the earlier mode request settles to prevent rearming.
      emergencyPending = true;
      clearInput(false);
      try { await api("mode", {mode}); }
      catch (error) { showError(error); }
    }
    return;
  }
  modeBusy = true;
  clearInput(false);
  renderControls();
  try {
    const result = await api("mode", {mode, ...extra});
    resetCalibrationProgress();
    // Begin renewal before the first status poll, which may outlast the calibration lease.
    if (mode === "calibrate" && result.mode === "calibrate" && state && !emergencyPending) {
      state.mode = result.mode;
      calibrationHeartbeat();
    }
    errorUntil = 0;
    await refresh();
  } catch (error) { showError(error); }
  finally {
    modeBusy = false;
    if (emergencyPending) {
      emergencyPending = false;
      await setMode("disarmed");
    }
    renderControls();
  }
}

function openPanel(id) {
  clearInput();
  if (state?.mode === "calibrate" && id !== "calibration") setMode("disarmed");
  document.querySelectorAll(".panel").forEach((panel) => { panel.hidden = panel.id !== id; });
  document.querySelectorAll("[data-panel]").forEach((button) => {
    const active = button.dataset.panel === id;
    button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
    if (active) text("page-title", button.textContent.trim().replace(/^\d+/, ""));
  });
  renderControls();
}

function renderControls() {
  const fresh = !!state && performance.now() - receivedAt <= statusMaxAge();
  document.querySelectorAll("[data-mode]").forEach((button) => {
    const mode = button.dataset.mode;
    if (mode === "walk") {
      // Enable a request after neutral; the backend remains the safety authority.
      // A stale/blocked readiness snapshot must not silently prevent asking why.
      button.disabled = !fresh || modeBusy || !["neutral", "hold"].includes(state.mode) ||
        state.neutral_remaining_s > 0 || state.walk_blockers.includes("neutral_ramping");
      button.title = fresh ? reasons(state.walk_blockers) || "启动行走策略" : "等待有效状态";
      return;
    }
    // Hold may start from disarmed (enable at the measured pose); the backend checks joints and limits.
    button.disabled = !fresh || modeBusy || !state.healthy || state.mode === "calibrate";
  });
  element("velocity-policy").disabled = !fresh || modeBusy || policyBusy || state.mode === "walk";
  const policies = (state?.policies || []).filter((policy) => policy.role !== "velocity");
  // Backend admission remains authoritative; the button only avoids impossible requests.
  // Get-up bundles (start_pose "current") start straight from disarmed or any pose, without the neutral ramp.
  const selectedPolicy = policies.find((policy) => policy.name === element("play-policy").value);
  const instantStart = selectedPolicy?.start_pose === "current";
  element("play-start").disabled = instantStart
    ? !fresh || modeBusy || policyBusy || !state.healthy || !["disarmed", "neutral", "hold"].includes(state.mode)
    : !fresh || modeBusy || policyBusy || !policies.length || !["neutral", "hold"].includes(state.mode) ||
      state.neutral_remaining_s > 0 || (state.play_blockers || []).includes("neutral_ramping");
  element("play-policy").disabled = !fresh || modeBusy || policyBusy || state.mode === "play";
  element("play-start").title = !fresh ? "等待有效状态" : instantStart
    ? (state.healthy ? "立即执行（卸力状态也可直接开始，会立刻上力）" : "状态不健康，不能开始")
    : reasons(state.play_blockers) || "开始播放所选动作";
  const reloadBtn = element("play-reload");
  const deleteBtn = element("play-delete");
  if (reloadBtn) reloadBtn.disabled = !fresh || modeBusy || policyBusy || state.mode !== "disarmed";
  if (deleteBtn) deleteBtn.disabled = !fresh || modeBusy || policyBusy || state.mode !== "disarmed" || !element("play-policy").value;
  document.querySelectorAll("[data-axis]").forEach((button) => { button.disabled = !canMove(); });
  element("enter-cal").disabled = !fresh || modeBusy || state.mode !== "disarmed";
  element("exit-cal").disabled = !fresh || state.mode !== "calibrate";
  document.querySelectorAll("[data-service]").forEach((button) => {
    const action = button.dataset.service;
    const completed = !STATELESS_ACTIONS.has(action) && completedServices.has(`${button.dataset.index}:${action}`);
    const held = state?.held_joints?.includes(Number(button.dataset.index)) ?? false;
    button.classList.toggle("service-completed", completed);
    button.textContent = `${completed ? "✓ " : ""}${SERVICE_LABELS[action]}${completed ? " · 已完成" : ""}`;
    button.title = SERVICE_TITLES[action] ||
      (completed ? "已获硬件成功确认，该关节保持力矩直到退出校准或任一操作失败" : "等待本次操作的硬件确认");
    button.disabled = !serviceReady() || gainBatch || (action === "enable" && held) || (action === "release" && !held);
  });
  const scanning = state?.servo_scan?.state === "running";
  for (const id of ["gain-read-group", "gain-write-group", "id-scan"]) element(id).disabled = !serviceReady() || gainBatch || scanning;
  element("id-write").disabled = !serviceReady() || gainBatch || scanning || !element("id-source").value;
  element("id-reset").disabled = !serviceReady() || gainBatch || scanning || !element("id-source").value ||
    (state?.held_joints?.length > 0) || state?.servo_scan?.state !== "done";
  element("export-status").disabled = !state;
  const capture = state?.capture;
  for (const id of ["capture-enabled", "capture-profile", "capture-duration"]) element(id).disabled = !capture || captureBusy;
  if (capture && !captureBusy) {
    element("capture-enabled").checked = capture.enabled;
    // Profile and duration are fixed for the life of a session; the server owns them.
    for (const id of ["capture-profile", "capture-duration"]) element(id).disabled = capture.enabled;
    if (capture.enabled) {
      element("capture-profile").value = capture.profile;
    }
  }
  element("capture-download").disabled = !capture?.download_ready;
  element("capture-download").title = capture?.download_ready ? "下载已完成的采集文件" : "停止采集并等待写入完成后可下载";
}

// Scanned servos -> the source dropdown.  Rebuilt only when the scan result changes, keeping the selection.
let idScanSignature = "";
function renderIdScan() {
  const scan = state.servo_scan;
  const mask = state.mask ?? 0;
  const online = (index) => Boolean(mask & (1 << index));
  for (const option of element("id-joint").options) {
    const taken = online(Number(option.value));
    option.disabled = taken;
    option.textContent = `${option.dataset.label}${taken ? "（在线，ID 已占用）" : ""}`;
  }
  const targets = element("id-joint");
  if (targets.selectedOptions[0]?.disabled) {
    const free = [...targets.options].find((option) => !option.disabled);
    if (free) targets.value = free.value;
  }
  const found = scan?.found ?? [];
  const signature = JSON.stringify([scan?.state, scan?.next_id, found, mask]);
  if (signature === idScanSignature) return;
  idScanSignature = signature;
  const select = element("id-source");
  const previous = select.value;
  select.replaceChildren();
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = !scan ? "请先扫描总线" : scan.state === "running" ? "扫描中…" :
    found.some((entry) => idSelectable(entry)) ? "选择要改写的舵机" : "没有可改写的舵机";
  select.append(placeholder);
  found.forEach((entry, order) => {
    const option = document.createElement("option");
    option.value = entry.id;
    option.textContent = idScanLabel(entry, order, online);
    option.disabled = !idSelectable(entry);
    select.append(option);
  });
  const keep = [...select.options].find((option) => option.value === previous && !option.disabled);
  select.value = keep ? previous : "";
  if (!scan) return;
  const shared = found.filter((entry) => entry.shared).length;
  const usable = found.filter((entry) => idSelectable(entry)).length;
  const faulted = found.filter((entry) => entry.device_error).length;
  text("id-result", scan.state === "running" ? `${SCAN_STATES.running}：ID ${scan.next_id}/${scan.max_id}，已找到 ${found.length} 个` :
    scan.state === "failed" ? `${SCAN_STATES.failed}：${SERVICE_ERRORS[scan.error] || scan.message || scan.error}，可重试` :
    scan.state === "cancelled" ? `${SCAN_STATES.cancelled}（退出校准或卸力），请重新扫描` :
    `${SCAN_STATES.done}：找到 ${found.length} 个舵机，可改写 ${usable} 个` +
      (faulted ? `；${faulted} 个舵机报错` : "") +
      (shared ? `；${shared} 个 ID 上有多个舵机重复，请断开其余、只留一个再扫描` : ""));
}

// Shared IDs cannot be addressed one servo at a time.  An online joint's ID (e.g. one written by mistake) stays
// selectable: the scan found a single servo there, and the write asks for an explicit confirmation.
function idSelectable(entry) {
  return !entry.shared;
}

function idScanLabel(entry, order, online) {
  const parts = [`#${order + 1} · ID ${entry.id}`];
  if (entry.position !== null) parts.push(`位置 ${entry.position}`);
  if (entry.joint) parts.push(`已是 ${entry.joint}${online(entry.joint_index) ? "（在线）" : ""}`);
  if (entry.shared) parts.push("⚠ 重复：多个舵机共用此 ID");
  if (entry.unstable) parts.push("应答不稳定");
  if (entry.device_error) {
    parts.push(entry.status ? `舵机报错（${servoStatusText(entry.status)}）` : "舵机报错");
  }
  return parts.join(" · ");
}

function serviceReady() {
  return !!state && performance.now() - receivedAt <= statusMaxAge() && !modeBusy && state.mode === "calibrate" &&
    state.calibration_acknowledged && !state.service_pending && !serviceBusy;
}

function buildJoints() {
  state.joints.forEach((name, index) => {
    const option = document.createElement("option");
    option.value = index;
    option.textContent = `${state.ids[index]} · ${name}`;
    element("chart-joint").append(option);
    const target = option.cloneNode(true);
    target.dataset.label = option.textContent;
    element("id-joint").append(target);
    const row = document.createElement("tr");
    row.dataset.group = Math.floor(state.ids[index] / ID_GROUP_SIZE) * ID_GROUP_SIZE;
    const label = document.createElement("td");
    label.textContent = `${name} / ${state.ids[index]}`;
    row.append(label);
    for (const kind of ["online", "torque", "position", "target", "mcu-target", "gains"]) {
      const cell = document.createElement("td");
      cell.id = `${kind}-${index}`;
      row.append(cell);
    }
    const operations = document.createElement("td");
    for (const [action, title] of Object.entries(SERVICE_LABELS)) {
      const button = document.createElement("button");
      button.dataset.service = action;
      button.dataset.index = index;
      button.textContent = title;
      button.addEventListener("click", () => (action === "gains_write" ? writeGains(index) : servo(action, index)));
      operations.append(button);
    }
    row.append(operations);
    element("servo-list").append(row);
  });
  tableBuilt = true;
}

// Returns the submitted sequence, or null when nothing was sent.
async function servo(action, index, gains = {}) {
  if (serviceBusy || !state?.calibration_acknowledged || state.service_pending) return null;
  // Entering calibration acknowledges the persistent on-page warning; no blocking dialog.
  serviceBusy = true;
  const generation = calibrationGeneration;
  completedServices.delete(`${index}:${action}`);
  renderControls();
  try {
    const confirm = action === "zero" || action === "gains_write" || action === "set_id" || action === "reset";
    const result = await api("servo", {action, index, confirm, ...gains},
      action === "gains_write" ? GAIN_WRITE_REPLY_TIMEOUT_MS : API_TIMEOUT_MS);
    if (generation === calibrationGeneration && state?.mode === "calibrate") {
      trackedService = {sequence: result.sequence, operation: SERVICE_OPERATIONS[action], index, action, sourceId: gains.source_id};
    }
    text("service-result", `操作 ${result.sequence} 已提交，等待硬件确认，不自动重试。`);
    await refresh();
    return result.sequence;
  } catch (error) { showError(error); return null; }
  finally { serviceBusy = false; renderControls(); }
}

// Kp from the input; a blank Kd keeps the joint's last read D (it must have been read).
function gainRequest(index) {
  const kp = Number(element("gain-kp").value);
  const [kpMin, kpMax] = state.servo_gain_limits?.kp || GAIN_KP_RANGE_FALLBACK;
  const [kdMin, kdMax] = state.servo_gain_limits?.kd || GAIN_KD_RANGE_FALLBACK;
  if (!Number.isInteger(kp) || kp < kpMin || kp > kpMax) throw new Error(`Kp 必须是 ${kpMin}–${kpMax} 的整数`);
  const kdText = element("gain-kd").value.trim();
  const known = state.servo_gains?.[index];
  const kd = kdText === "" ? (known?.known ? known.eeprom_d : NaN) : Number(kdText);
  if (kdText === "" && !known?.known) throw new Error(`Kd 留空需要先读取 ${state.joints[index]} 的增益`);
  if (!Number.isInteger(kd) || kd < kdMin || kd > kdMax) throw new Error(`Kd 必须是 ${kdMin}–${kdMax} 的整数`);
  return {kp, kd};
}

function gainsMatch(index, {kp, kd}) {
  const known = state.servo_gains?.[index];
  return !!known?.known && known.eeprom_p === kp && known.eeprom_d === kd && known.live_p === kp && known.live_d === kd;
}

async function writeGains(index) {
  let gains;
  try { gains = gainRequest(index); } catch (error) { showError(error); return; }
  await servo("gains_write", index, gains);
}

// Wait for the hardware reply to one submitted operation; the regular status poll updates `state`.
async function waitForReply(sequence, action) {
  const until = performance.now() + (action === "gains_write" ? GAIN_WRITE_REPLY_TIMEOUT_MS : GAIN_REPLY_TIMEOUT_MS);
  while (performance.now() < until) {
    if (state?.mode !== "calibrate") return null;
    const reply = state.service_reply;
    if (!state.service_pending && reply?.sequence === sequence) return reply;
    await new Promise((resolve) => setTimeout(resolve, STATUS_POLL_MS / 2));
  }
  return null;
}

// Serialize writes; only an offline target or a failed pre-write probe is safe to skip.
async function gainGroup(action) {
  if (gainBatch || !serviceReady()) return;
  const indices = [...document.querySelectorAll("#servo-list tr")].map((row, index) => [row, index])
    .filter(([row]) => !row.hidden).map(([, index]) => index);
  gainBatch = true;
  renderControls();
  const generation = calibrationGeneration;
  const offline = [];
  let done = 0, skipped = 0;
  const summary = () => `完成 ${done} 个关节${skipped ? `，${skipped} 个已一致跳过` : ""}` +
    (offline.length ? `，${offline.length} 个离线跳过（ID ${offline.join("、")}）` : "");
  try {
    for (const index of indices) {
      while (!serviceReady() && state?.mode === "calibrate" && generation === calibrationGeneration)
        await new Promise((resolve) => setTimeout(resolve, STATUS_POLL_MS / 2));
      if (!serviceReady() || generation !== calibrationGeneration) throw new Error("校准会话已结束，已停止");
      const name = state.joints[index], id = state.ids[index];
      let gains = {};
      if (action === "gains_write") {
        if (!(state.recent_servo_mask & (1 << index))) { offline.push(id); continue; }
        gains = gainRequest(index);
        // Already in EEPROM and RAM: nothing to write.
        if (gainsMatch(index, gains)) { skipped += 1; continue; }
      }
      text("gain-batch-result", `${SERVICE_LABELS[action]} ${name}（${done + skipped + offline.length + 1}/${indices.length}）…`);
      const sequence = await servo(action, index, gains);
      if (sequence === null) throw new Error(`${name} 提交失败，已停止`);
      const reply = await waitForReply(sequence, action);
      if (!reply) throw new Error(`${name} 未收到硬件回复，已停止`);
      if (action === "gains_write" && reply.error === 6) { offline.push(id); continue; }
      if (reply.error) throw new Error(serviceReplyText(reply));
      done += 1;
    }
    text("gain-batch-result", `${summary()}。`);
  } catch (error) {
    text("gain-batch-result", `${summary()}，已中止。`);
    showError(error);
  } finally { gainBatch = false; renderControls(); }
}

function renderGains(index) {
  const cell = element(`gains-${index}`);
  const gains = state.servo_gains?.[index];
  cell.classList.add("gain-cell");
  if (!gains?.known) {
    cell.textContent = "未读取";
    cell.title = "等待硬件遥测或进入校准后点击“读增益”";
    cell.classList.remove("gain-warn", "gain-bad");
    return;
  }
  const mismatch = gains.eeprom_p !== gains.live_p || gains.eeprom_d !== gains.live_d;
  const livePolicyOverride = Boolean(state.live_gains_active && mismatch);
  cell.textContent = `${gains.eeprom_p}/${gains.eeprom_d} · ${gains.live_p}/${gains.live_d}`;
  cell.title = `EEPROM P ${gains.eeprom_p} D ${gains.eeprom_d}；RAM P ${gains.live_p} D ${gains.live_d}` +
    (livePolicyOverride ? "（当前动作临时 RAM 增益覆盖，卸力自动恢复）" : "") +
    `；${gains.age_s} 秒前更新；本次启动已改写 EEPROM ${gains.eeprom_writes}/${state.servo_gain_limits?.writes_per_joint ?? "—"} 次`;
  cell.classList.toggle("gain-bad", mismatch && !livePolicyOverride);
  cell.classList.toggle("gain-warn", !mismatch && gains.live_p !== state.servo_live_kp);
}

function resetCalibrationProgress() {
  if (element("id-confirm").open) element("id-confirm").close("cancel");
  if (element("id-reset-confirm").open) element("id-reset-confirm").close("cancel");
  completedServices.clear();
  trackedService = null;
  calibrationGeneration += 1;
}

function updateCalibrationProgress() {
  // Ignore old replies left in status after exiting/re-entering calibration.
  if (state.mode !== "calibrate") {
    resetCalibrationProgress();
    return;
  }
  const reply = state.service_reply;
  if (!trackedService || !reply ||
      !["sequence", "operation", "index"].every((key) => reply[key] === trackedService[key])) return;
  if (reply.error === 0 && HOLD_ACTIONS.has(trackedService.action)) {
    completedServices.add(`${trackedService.index}:${trackedService.action}`);
  } else if (reply.error === 0 && RELEASE_ACTIONS.has(trackedService.action)) {
    // The MCU released this joint (gain write or single-joint release); it is no longer held.
    for (const action of HOLD_ACTIONS) completedServices.delete(`${trackedService.index}:${action}`);
    if (trackedService.action === "set_id") {
      const sourceIndex = state.ids.indexOf(trackedService.sourceId);
      for (const action of HOLD_ACTIONS) completedServices.delete(`${sourceIndex}:${action}`);
    }
  } else if (reply.error !== 0) {
    // The MCU releases every held joint on any failed operation; never show stale holds.
    completedServices.clear();
  }
  trackedService = null;
}

function detailList(id, pairs) {
  element(id).replaceChildren(...pairs.map(([name, value]) => {
    const row = document.createElement("div");
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = name;
    description.textContent = value;
    row.append(term, description);
    return row;
  }));
}

function drawChart() {
  const index = Number(element("chart-joint").value);
  const position = state.positions[index];
  const motion = MOTION_MODES.includes(state.mode);
  const target = motion ? state.targets[index] : null;
  if (!Number.isFinite(position)) return;
  // Calibration uses separate service commands; old motion goals are not active goals.
  if (history.length && Number.isFinite(history.at(-1).target) !== Number.isFinite(target)) history = [];
  history.push({position, target});
  if (history.length > CHART_SAMPLES) history.shift();
  const values = history.flatMap((sample) => [sample.position, sample.target]).filter(Number.isFinite);
  const low = Math.min(...values);
  const span = Math.max(CHART_MIN_SPAN_RAD, Math.max(...values) - low);
  for (const kind of ["position", "target"]) {
    const points = history.map((sample, offset) => {
      if (!Number.isFinite(sample[kind])) return "";
      const horizontal = offset * CHART_WIDTH / (CHART_SAMPLES - 1);
      const vertical = CHART_HEIGHT - CHART_PADDING - (sample[kind] - low) / span * (CHART_HEIGHT - CHART_PADDING * 2);
      return `${horizontal},${vertical}`;
    });
    element(`${kind}-line`).setAttribute("points", points.join(" "));
  }
  text("chart-value", motion ? `实际 ${angle(position)} · Linux ${angle(target)} · MCU ${angle(state.mcu_targets[index])} rad` :
    `实际 ${angle(position)} rad · ${state.mode === "calibrate" ? "校准独立控制，运动目标不适用" : "已卸力，运动目标不适用"}`);
}

function formatActuatorGains(actuator) {
  if (!actuator) return "未声明";
  const ramNote = state?.auto_policy_ram_gains ? "（播放自动写 RAM）" : "";
  if (actuator.kp_fw_legs != null && actuator.kp_fw_others != null) {
    return `腿 P=${actuator.kp_fw_legs} / 臂头 P=${actuator.kp_fw_others}${ramNote}`;
  }
  if (actuator.kp_fw != null && actuator.kp_fw_arms != null) {
    return `腿 P=${actuator.kp_fw} / 臂头 P=${actuator.kp_fw_arms}${ramNote}`;
  }
  return actuator.kp_fw ?? "未声明";
}

function updatePolicyOptions(select, names, defaultText) {
  const values = defaultText ? ["", ...names] : names;
  const previous = select.value;
  if ([...select.options].map((option) => option.value).join("\n") !== values.join("\n")) {
    select.replaceChildren(...values.map((value) => new Option(value || defaultText, value)));
    if (values.includes(previous)) select.value = previous;
  }
}

function renderPlayback() {
  const registry = state.policies || [];
  const gaits = element("velocity-policy");
  updatePolicyOptions(gaits, registry.filter((p) => p.role === "velocity" && p.name !== "walk").map((p) => p.name), "默认行走");
  if (state.mode === "walk") gaits.value = (state.active_velocity_policy && state.active_velocity_policy !== "walk") ? state.active_velocity_policy : "";
  const policies = registry.filter((p) => p.role !== "velocity");
  const select = element("play-policy");
  updatePolicyOptions(select, policies.map((p) => p.name));
  const playback = state.playback;
  const chosen = policies.find((policy) => policy.name === (playback?.policy || select.value));
  const errors = Object.entries(state.policy_errors || {});
  let hint;
  if (playback) hint = `${PLAY_STAGES[playback.stage] || playback.stage} · ${playback.policy}`;
  else if (!policies.length) hint = errors.length ? "动作策略加载失败，见下方原因。" : "models 目录中没有动作策略，请用 tools/deploy_policy.py 部署。";
  else hint = reasons(state.play_blockers) || "检查通过，可以开始播放。";
  text("play-hint", hint);
  const seconds = (value) => Number.isFinite(value) ? `${value.toFixed(SECONDS_DECIMALS)} s` : "—";
  const rows = [];
  if (playback) {
    rows.push(["播放进度", playback.progress === null ? `${playback.step} 步` :
      `${Math.round(playback.progress * PERCENT_SCALE)}% · 参考帧 ${playback.frame} / ${playback.frames - 1}`]);
    rows.push(["已推理步数", playback.policy_steps], ["已用时间", seconds(playback.elapsed_s)]);
  } else if (state.last_playback) {
    rows.push(["上次播放", `${state.last_playback.policy} · ${PLAY_END_REASONS[state.last_playback.reason] || state.last_playback.reason}`]);
    const summary = state.last_playback.summary;
    if (summary) {
      rows.push(["上次体检结论", `${PLAY_VERDICTS[summary.verdict] || summary.verdict} · 最大倾角 ${summary.max_tilt_deg}°（帧 ${summary.max_tilt_frame}，俯仰 ${summary.max_pitch_deg}° / 横滚 ${summary.max_roll_deg}°）`]);
      if (summary.top_lag_joints?.length) {
        rows.push(["跟踪滞后 Top3", summary.top_lag_joints.map((j) => `ID${j.id} ${j.joint} ${j.mae_rad} rad`).join("；")]);
      }
      rows.push(["推理耗时均值 / 峰值", `${summary.inference_ms_mean} / ${summary.inference_ms_max} ms`]);
      if (summary.max_load_joint) {
        rows.push(["播放峰值负载", `${summary.max_load_pct}%（${summary.max_load_joint}）`]);
      }
      const offEntries = Object.entries(summary.offline_ticks || {});
      rows.push(["播放期总线缺帧", offEntries.length ? offEntries.map(([id, cnt]) => `ID${id}:${cnt}次`).join("，") : "无"]);
    }
  }
  if (chosen) {
    rows.push(["任务", chosen.task], ["参考时长", chosen.frames ? `${seconds(chosen.duration_s)} · ${chosen.frames} 帧` : "持续运行，手动停止"],
      ["观测 / 动作维度", `${chosen.observation_dim} / ${chosen.joints.length}`],
      ["训练舵机 P 增益", formatActuatorGains(chosen.actuator)]);
    if (chosen.actuator?.delay_min_ms != null && chosen.actuator?.delay_max_ms != null) {
      const nom = chosen.actuator.delay_nominal_ms != null ? `（标称 ${chosen.actuator.delay_nominal_ms} ms）` : "";
      rows.push(["训练延迟窗口", `${chosen.actuator.delay_min_ms}–${chosen.actuator.delay_max_ms} ms${nom}`]);
    }
    rows.push(["姿态阈值 (重力 Z)", angle(chosen.fall_gravity_z)],
      ["部署状态", chosen.deployment_status], ["来源契约", chosen.source]);
  }
  for (const [name, error] of errors) rows.push([`加载失败 · ${name}`, error]);
  detailList("play-detail", rows);
}

function renderMotionStatus(lightweight = false) {
  text("connection", state.healthy ? "● mozi 已就绪" : "○ 已连接 / 等待硬件");
  text("mode", MODE_NAMES[state.mode] || state.mode);
  text("policy-state", POLICY_NAMES[state.policy_state] || "等待策略状态");
  text("age", state.feedback_age_ms === null ? "—" : `${Math.round(state.feedback_age_ms)} ms`);
  text("joints", `${state.ids.filter((id, index) => state.mask & (1 << index)).length} / ${state.ids.length}`);
  const envBadge = [];
  if (!lightweight && Number.isFinite(state.battery_min_v)) envBadge.push(`${state.battery_min_v.toFixed(1)}V`);
  if (!lightweight && Number.isFinite(state.servo_max_temp_c)) envBadge.push(`${state.servo_max_temp_c}°C`);
  text("preflight", (state.hardware_ready ? "硬件预检通过" : "等待硬件预检") + (envBadge.length ? ` · ${envBadge.join(" / ")}` : ""));
  text("imu", `${state.imu_ready ? "就绪" : "初始化"} / ${state.enabled ? "使能" : "卸力"}`);
  const blockers = reasons(state.walk_blockers);
  const hint = blockers || (state.mode === "walk" ? `当前步态 ${(state.active_velocity_policy && state.active_velocity_policy !== "walk") ? state.active_velocity_policy : "默认行走"}，按住方向键发送速度指令。` : "检查通过，可以启动所选步态。");
  text("walk-hint", lightweight ? `${hint} · 状态 A/B 轻量档，详细遥测暂停刷新` : hint);
}

function render() {
  if (!tableBuilt) buildJoints();
  updateCalibrationProgress();
  renderMotionStatus();
  const blockers = reasons(state.walk_blockers);
  const warnings = [];
  if (Number.isFinite(state.battery_min_v) && Number.isFinite(state.battery_low_warn_v) && state.battery_min_v < state.battery_low_warn_v) {
    warnings.push(`舵机供电偏低 (${state.battery_min_v.toFixed(1)} V < ${state.battery_low_warn_v} V)`);
  }
  if (Number.isFinite(state.servo_max_temp_c) && Number.isFinite(state.servo_temp_warn_c) && state.servo_max_temp_c >= state.servo_temp_warn_c) {
    warnings.push(`舵机温度偏高 (${state.servo_max_temp_c}°C)`);
  }
  if (state.gyro_drift_warning?.drifting) {
    warnings.push(`静止陀螺仪漂移 ${state.gyro_drift_warning.deg_s}°/s，建议在「链路诊断」重新校准零偏`);
  }
  renderStatusNotice(warnings);
  const checks = [[state.healthy, "完整反馈、IMU 与舵机预检"],
    [state.enabled, "MCU 使能确认"],
    [state.enabled && !state.walk_blockers.includes("neutral_ramping"), `默认姿态渐变${state.neutral_remaining_s > 0 ? ` · 剩余 ${state.neutral_remaining_s.toFixed(SECONDS_DECIMALS)} s` : ""}`],
    [state.walk_ready, blockers || "行走安全检查通过"]];
  element("readiness").replaceChildren(...checks.map(([ready, label]) => {
    const item = document.createElement("li");
    item.classList.toggle("ready", ready);
    item.textContent = label;
    return item;
  }));
  text("input-state", state.input_fresh ? "指令租约有效" : "指令已归零");
  text("inferences", state.policy_steps);
  text("sent-sequence", state.sent_command_sequence);
  text("ack-sequence", state.command_sequence);
  text("velocity", `vx ${angle(state.effective_velocity.vx)} · vy ${angle(state.effective_velocity.vy)} · ω ${angle(state.effective_velocity.vtheta)}`);
  state.joints.forEach((name, index) => {
    const onlineCell = element(`online-${index}`);
    const overrange = (state.overrange_joints || []).includes(name);
    onlineCell.classList.toggle("overrange", overrange);
    onlineCell.textContent = !(state.recent_servo_mask & (1 << index)) ? "离线（2 秒内无反馈）" :
      overrange ? "在线 · 超出编码器范围" : state.mask & (1 << index) ? "本周期有效" :
      state.feedback_degraded ? "缺帧（沿用旧值）" : "本周期缺帧";
    const tipParts = [];
    const volt = state.servo_voltages_v?.[index];
    const temp = state.servo_temps_c?.[index];
    const load = state.servo_loads_pct?.[index];
    const drops = state.servo_missing_counts?.[index];
    if (Number.isFinite(volt)) tipParts.push(`电压 ${volt.toFixed(1)}V`);
    if (Number.isFinite(temp)) tipParts.push(`温度 ${temp}°C`);
    if (Number.isFinite(load)) tipParts.push(`负载 ${load.toFixed(1)}%`);
    if (Number.isFinite(drops) && drops > 0) tipParts.push(`累计缺帧 ${drops}`);
    if (tipParts.length) onlineCell.title = tipParts.join(" · ");
    const held = (state.held_joints || []).includes(index);
    text(`torque-${index}`, state.mode === "calibrate" ? (held ? "使能" : "卸力") : "—");
    element(`torque-${index}`).classList.toggle("torque-held", state.mode === "calibrate" && held);
    text(`position-${index}`, angle(state.positions[index]));
    for (const [kind, value] of [["target", state.targets[index]], ["mcu-target", state.mcu_targets[index]]]) {
      const cell = element(`${kind}-${index}`);
      const motion = MOTION_MODES.includes(state.mode);
      cell.textContent = motion ? angle(value) : "—";
      cell.title = motion ? "运动请求角，不代表实际到位或限幅后的寄存器目标" :
        `历史运动目标 ${angle(value)} rad；当前模式不使用此值，校准结果请查看操作回执和实际位置`;
    }
    renderGains(index);
  });
  text("gain-expected", state.servo_live_kp ?? "—");
  if (state.servo_gain_limits) {
    text("gain-interval", state.servo_gain_limits.write_interval_s);
    text("gain-limit", state.servo_gain_limits.writes_per_joint);
  }
  renderIdScan();
  if (state.service_pending?.operation === SCAN_OPERATION) text("service-result", "正在扫描总线（只读）…");
  else if (state.service_pending) text("service-result", `等待操作 ${state.service_pending.sequence} 的 MCU 回复…`);
  else if (state.service_reply) {
    text("service-result", serviceReplyText(state.service_reply));
  }
  const imuVector = (values) => state.imu_sample_received === false ? "未收到采样" :
    Array.isArray(values) ? values.map(angle).join(" / ") : "不可用";
  const imuDetails = [["策略传感器 X / Y / Z 加速度 (m/s²)", imuVector(state.acceleration_ms2)],
    ["加速度模长 (m/s²)", angle(state.acceleration_norm_ms2)],
    ["策略传感器 X / Y / Z 加速度 (g)", imuVector(state.acceleration_g)],
    ["加速度模长 (g)", angle(state.acceleration_norm_g)],
    ["IMU 样本状态", state.imu_sample_fresh ? "有效" : "未收到有效样本 / 已过期"],
    ["有效采样接收年龄 (ms)", angle(state.imu_age_ms)],
    ["原始角速度 · 传感器系 (rad/s)", imuVector(state.uncorrected_gyro_rad_s || state.policy_gyro_rad_s)],
    ["已应用零偏 · 传感器系 (rad/s)", imuVector(state.gyro_calibration?.bias_rad_s || [0, 0, 0])],
    ["策略角速度 · 零偏补偿后未滤波 (rad/s)", imuVector(state.policy_gyro_rad_s)],
    ["机体角速度 · 滤波监测 (rad/s)", state.imu_ready ? imuVector(state.body_gyro_rad_s) : "姿态初始化中"],
    ["机体投影重力", state.imu_ready ? imuVector(state.projected_gravity) : "姿态初始化中"],
    ["行走重力 Z 上限", angle(state.gravity_z_limit)], ["IMU 数据间隙", state.imu_gaps],
    ["静止陀螺仪漂移", state.gyro_drift_warning
      ? (state.gyro_drift_warning.drifting ? `偏高（${state.gyro_drift_warning.deg_s}°/s，建议重校）` : `正常（${state.gyro_drift_warning.deg_s}°/s）`)
      : "—"]];
  for (const id of IMU_DETAIL_IDS) detailList(id, imuDetails);
  const gyroCal = state.gyro_calibration;
  const gyroCalNames = {uncalibrated: "未校准", loaded: "已加载校准", collecting: "采集中，请保持静止",
    complete: "校准成功，已应用", failed: "校准未完成，原零偏保持不变"};
  text("gyro-cal-state", gyroCal ? `${gyroCalNames[gyroCal.state] || gyroCal.state} · ${gyroCal.samples} 个样本${gyroCal.error ? " · " + gyroCal.error : ""}` : "当前服务不支持校准，请更新服务");
  element("gyro-cal-start").disabled = !gyroCal || state.mode !== "disarmed" || state.enabled || !state.imu_sample_fresh || gyroCal.state === "collecting";
  element("gyro-cal-cancel").disabled = gyroCal?.state !== "collecting";
  renderAccelCalibration();
  detailList("link-detail", [["Linux / MCU 超期", `${state.overruns} / ${state.mcu_overruns}`],
    ["诊断版本", state.diagnostics?.diagnostics_version || "旧版 / 无链路日志"],
    ["运行会话", state.diagnostics?.run_id || "不可用"],
    ["日志队列丢弃", state.diagnostics?.log_drops ?? "不可用"],
    ["MCU 诊断接收年龄 (ms)", angle(state.mcu_diagnostic_age_ms)],
    ["MCU 锁存故障", state.mcu_diagnostic?.fault_names?.join(" / ") || (state.mcu_diagnostic ? "无" : "未收到，请检查固件版本 / 桥接")],
    ["MCU 故障时缺失 ID", state.mcu_diagnostic?.fault_offline_ids?.join(", ") || "无记录 / 无缺失"],
    ["MCU 故障命令序列", state.mcu_diagnostic?.fault_count ? state.mcu_diagnostic.fault_command_sequence : "无记录"],
    ["MCU 最近命令拒绝", state.mcu_diagnostic?.rejection_names?.join(" / ") || "无记录"],
    ["最近策略推理 (ms)", angle(state.policy_inference_ms)],
    ["上次安全故障", reasons(state.fault_details?.blockers) || "无"],
    ["MCU 拒绝命令", state.mcu_invalid_commands], ["Linux 无效反馈", state.invalid_feedback],
    ["上报合并 / 丢弃", state.report_drops], ["离线 ID", state.ids.filter((id, index) => !(state.mask & (1 << index))).join(", ") || "无"],
    ["超出编码器范围 ID", state.joints.map((name, index) => ((state.overrange_joints || []).includes(name) ? state.ids[index] : null))
      .filter((id) => id !== null).join(", ") || "无"],
    ["累计缺帧计数 (ID:次)", (state.servo_missing_counts || [])
      .map((count, index) => (count > 0 ? `${state.ids[index]}:${count}` : null)).filter(Boolean).join(", ") || "无"],
    ["舵机最低电压 / 最高温", `${Number.isFinite(state.battery_min_v) ? `${state.battery_min_v.toFixed(1)} V` : "等待遥测"} / ${Number.isFinite(state.servo_max_temp_c) ? `${state.servo_max_temp_c}°C` : "—"}`],
    ["舵机峰值负载 / 遥测年龄", `${Number.isFinite(state.servo_max_load_pct) ? `${state.servo_max_load_pct.toFixed(1)}%` : "—"} / ${Number.isFinite(state.telemetry_age_ms) ? `${Math.round(state.telemetry_age_ms)} ms` : "未收到"}`],
    ["分体 RAM 增益同步", state.auto_policy_ram_gains ? (state.live_gains_active ? "已启用（当前动作 RAM 覆盖中）" : "已启用（待机使用 EEPROM）") : "已关闭"],
    ["阻塞原因", reasons(state.health_blockers) || "无"]]);
  renderCaptureDetails();
  renderPlayback();
  if (!canMove()) clearInput(false);
  renderControls();
  drawChart();
}

function renderStatusNotice(warnings = []) {
  const blockers = state.mode === "walk" ? reasons(state.walk_blockers) : "";
  const issue = state.fault || (performance.now() < errorUntil ? errorMessage : "") || blockers;
  const reminder = "请支撑机体，确认关节方向与机械限位。Esc 随时卸力。";
  text("notice", issue || (warnings.length ? `提示：${warnings.join("；")}。Esc 随时卸力。` : reminder));
  element("notice").classList.toggle("error", !!issue);
}

function renderCaptureDetails() {
  const capture = state.capture;
  const pairs = (values) => Object.entries(values || {}).map(([name, value]) => `${name} ${value}`).join(" · ");
  detailList("capture-detail", capture ? [
    ["采集状态", CAPTURE_STATES[capture.state] || capture.state],
    ["会话号", capture.session_id || "尚未采集"],
    ["剩余时长 (s)", capture.enabled ? angle(capture.remaining_s) : "未在采集"],
    ["档位速率 (Hz，0=逐次)", pairs(capture.rates_hz)],
    ...(capture.profile === "latency" ? [["MCU 延迟录制", capture.latency?.firmware_acknowledged ? `已确认，MCU 丢记录 ${capture.latency.mcu_dropped ?? 0}` : "尚未收到确认；需配套 MCU 固件" ]] : []),
    ["已接收记录", pairs(capture.accepted) || "无"],
    ["已写入 / 字节", `${capture.written} / ${capture.bytes}`],
    ["队列占用", `${capture.queued} / ${capture.queue_capacity}`],
    ["丢弃 / 按档位降采样", `${capture.dropped} / ${capture.sampled_out}`],
    ["写入耗时 CPU / 墙钟 (s)", `${angle(capture.writer_cpu_s)} / ${angle(capture.writer_wall_s)}`],
    ["单次入队最大 (µs)", angle(capture.enqueue_max_us)],
    ["结束原因", CAPTURE_REASONS[capture.reason] || capture.reason || "无"],
    ["采集错误", capture.error || "无"],
  ] : [["采集状态", "旧版 Linux，不支持链路采集"]]);
}

async function refresh() {
  if (updating) return;
  updating = true;
  try {
    if (STATUS_AB_MOTION && state?.mode === "walk") {
      const motion = await api("status/motion");
      if (motion.mode === "walk") {
        Object.assign(state, motion);
        receivedAt = performance.now();
        renderMotionStatus(true);
        renderStatusNotice();
        renderCaptureDetails();
        if (!canMove()) clearInput(false);
        renderControls();
        return;
      }
    }
    state = await api("status");
    receivedAt = performance.now();
    render();
  } catch (error) {
    state = null;
    for (const row of element("servo-list").rows) row.cells[1].textContent = "连接中断";
    resetCalibrationProgress();
    for (const id of IMU_DETAIL_IDS) detailList(id, [["姿态与传感器", "连接中断，等待有效状态"]]);
    history = [];
    clearInput(false);
    renderControls();
    text("connection", "连接中断 / 控制已禁用");
    text("mode", "状态未知");
    text("policy-state", "连接中断，无法确认策略状态");
    text("age", "已失联");
    text("joints", "— / —");
    text("imu", "状态未知");
    text("preflight", "请恢复连接后重新检查");
    text("walk-hint", "状态连接中断，运动输入已清除。");
    showError(error);
  } finally { updating = false; }
}

// ---- joint direction test panel ----
let jointTest = null;
let jointTestBusy = false;
let jointTestBuilt = false;

async function jointTestRefresh() {
  try { jointTest = await api("joint-test"); renderJointTest(); }
  catch (error) { text("jt-status", `无法读取关节测试状态：${error.message || error}`); }
}

async function jointTestAction(body) {
  if (jointTestBusy) return;
  jointTestBusy = true;
  try { jointTest = await api("joint-test", body); renderJointTest(); }
  catch (error) { showError(error); }
  finally { jointTestBusy = false; renderJointTest(); }
}

function buildJointTest() {
  const list = element("jt-list");
  list.textContent = "";
  for (const row of jointTest.joints) {
    const tr = document.createElement("tr");
    tr.id = `jt-row-${row.name}`;
    const cells = [String(row.id), row.name, `${row.description}（${row.offset_rad > 0 ? "+" : ""}${row.offset_rad.toFixed(OFFSET_RAD_DECIMALS)} rad）`];
    for (const value of cells) { const td = document.createElement("td"); td.textContent = value; tr.append(td); }
    const ops = document.createElement("td");
    for (const [label, body, cls] of [["测试", {action: "start", name: row.name}, "primary"],
                                      ["✓ 一致", {action: "result", name: row.name, matches: true}, ""],
                                      ["✗ 相反", {action: "result", name: row.name, matches: false}, "danger"]]) {
      const button = document.createElement("button");
      button.textContent = label; if (cls) button.className = cls;
      button.dataset.jt = body.action;
      button.addEventListener("click", () => jointTestAction(body));
      ops.append(button);
    }
    const apply = document.createElement("button");
    apply.id = `jt-apply-${row.name}`;
    apply.className = "danger";
    apply.dataset.jt = "apply";
    apply.hidden = true;
    apply.addEventListener("click", () => applyMotorSign(row.name));
    ops.append(apply);
    tr.append(ops);
    for (const kind of ["delta", "verdict"]) { const td = document.createElement("td"); td.id = `jt-${kind}-${row.name}`; tr.append(td); }
    list.append(tr);
  }
  jointTestBuilt = true;
}

async function motorSignsAction(body, question) {
  if (jointTestBusy || !confirm(question)) return;
  jointTestBusy = true;
  try { await api("motor-signs", body); jointTest = await api("joint-test"); }
  catch (error) { showError(error); }
  finally { jointTestBusy = false; renderJointTest(); }
}

function applyMotorSign(name) {
  const sign = jointTest?.joints.find((row) => row.name === name)?.result?.suggested_sign;
  if (sign !== 1 && sign !== -1) return;
  motorSignsAction({name, sign}, `把本机 ${name} 的方向改为 ${sign}？保存在板子上并立即发给 MCU，之后请重新测试这个关节。`);
}

function renderMotorSigns() {
  const signs = jointTest.motor_signs;
  if (!signs) return;
  const changed = Object.entries(signs.overrides).map(([name, sign]) => `${name} ${sign > 0 ? "+1" : "-1"}`);
  const confirmed = signs.confirmed === true ? "MCU 已确认" : signs.confirmed === false ? "等待 MCU 确认（确认前不能上力）" : "等待 MCU 遥测";
  text("jt-signs", (signs.error ? `方向文件无法读取，已用默认方向并禁止上力：${signs.error}。请重新设置或恢复默认。` : "") +
       (changed.length ? `本机与默认不同的关节：${changed.join("、")}。` : "本机使用默认方向。") + confirmed +
       (signs.persistent ? "" : "（未配置保存路径，重启后丢失）"));
  element("jt-signs-reset").disabled = jointTestBusy || state?.mode !== "disarmed" || (!changed.length && !signs.error);
}

element("jt-signs-reset").addEventListener("click", () =>
  motorSignsAction({reset: true}, "把本机所有关节方向恢复为固件默认值？之前改过的关节需要重新测试。"));

function renderJointTest() {
  if (!jointTest) return;
  if (!jointTestBuilt) buildJointTest();
  const active = jointTest.active;
  const neutralReady = state?.mode === "neutral" && (state.neutral_remaining_s || 0) <= 0 && state.healthy;
  text("jt-status", active ? `正在测试 ${active.name}：${active.elapsed_s.toFixed(SECONDS_DECIMALS)} / ${active.total_s.toFixed(SECONDS_DECIMALS)} s，当前位移 ${(active.peak_delta_rad * DEGREES_PER_HALF_TURN / Math.PI).toFixed(DEGREE_DECIMALS)}°`
       : neutralReady ? "就绪：选择一个关节点击“测试”。" : "请先托住机体并进入默认姿态，等待渐变完成后再测试。");
  let done = 0, reversed = [];
  for (const row of jointTest.joints) {
    const result = row.result || {};
    const delta = result.measured_delta_rad;
    text(`jt-delta-${row.name}`, Number.isFinite(delta) ? `${(delta * DEGREES_PER_HALF_TURN / Math.PI).toFixed(DEGREE_DECIMALS)}°` : "—");
    const verdict = element(`jt-verdict-${row.name}`);
    if (result.matches === true) { verdict.textContent = "✓ 一致"; done += 1; }
    else if (result.matches === false) { verdict.textContent = `✗ 相反：MOTOR_SIGN ${row.motor_sign} → ${result.suggested_sign}`; done += 1; reversed.push(`${row.id} ${row.name}`); }
    else verdict.textContent = Number.isFinite(delta) ? "已测试，待确认" : "未测试";
    const apply = element(`jt-apply-${row.name}`);
    apply.hidden = result.matches !== false || row.sign_locked || result.suggested_sign === row.motor_sign;
    apply.textContent = `改为 ${result.suggested_sign > 0 ? "+1" : "-1"}`;
    apply.title = row.sign_locked ? "肩俯仰方向固定在固件中" : state?.mode !== "disarmed" ? "先卸力" : "保存到本机并发给 MCU";
    if (result.matches === false && row.sign_locked) verdict.textContent += "（肩俯仰方向只能改代码并重新烧录）";
    element(`jt-row-${row.name}`).classList.toggle("jt-active", active?.name === row.name);
    element(`jt-row-${row.name}`).querySelectorAll("button").forEach((button) => {
      button.disabled = jointTestBusy || (button.dataset.jt === "start" && (!neutralReady || !!active)) ||
                        (button.dataset.jt === "apply" && state?.mode !== "disarmed");
    });
  }
  text("jt-summary", `已确认 ${done} / ${jointTest.joints.length} 个关节。` +
       (reversed.length ? `方向相反：${reversed.join("、")}。` : done ? "目前没有发现方向相反的关节。" : ""));
  renderMotorSigns();
  const names = Object.keys(jointTest.suggested_signs);
  const pyLines = names.map((name) => `    "${name}": ${jointTest.suggested_signs[name].toFixed(1)},${jointTest.suggested_signs[name] !== jointTest.motor_signs_python[name] ? "  # 已改" : ""}`);
  text("jt-python", `# python/mozi/constants.py\nMOTOR_SIGN = {\n${pyLines.join("\n")}\n}`);
  text("jt-mcu", `// sketch/mozi_config.h (MOTOR_TO_ID order: 12,11,10,13–15, 22,21,20,23–25, 30–32, 40–42, 50)\nconstexpr float MOTOR_SIGNS[MOTOR_COUNT] = {\n  ${names.map((name) => String(jointTest.suggested_signs[name])).join(", ")}\n};`);
}

element("jt-clear").addEventListener("click", () => jointTestAction({action: "clear"}));
setInterval(() => { if (!element("jointtest").hidden) jointTestRefresh(); }, JOINT_TEST_POLL_MS);

document.querySelectorAll("[data-mode]").forEach((button) => button.addEventListener("click", () => {
  const mode = button.dataset.mode;
  const gait = mode === "walk" && element("velocity-policy").value;
  setMode(mode, gait ? {policy: gait} : {});
}));
document.querySelectorAll("[data-panel], [data-open]").forEach((button) => button.addEventListener("click", () => openPanel(button.dataset.panel || button.dataset.open)));
element("stop").addEventListener("click", () => setMode("disarmed"));
element("play-start").addEventListener("click", () => setMode("play", {policy: element("play-policy").value}));
element("play-policy").addEventListener("change", () => { if (state) { renderPlayback(); renderControls(); } });
if (element("play-reload")) {
  element("play-reload").addEventListener("click", async () => {
    if (policyBusy || state?.mode !== "disarmed") return;
    policyBusy = true;
    renderControls();
    text("play-hint", "正在从磁盘热重载动作策略…");
    try {
      const res = await api("policies/reload", {}, POLICY_API_TIMEOUT_MS);
      errorUntil = 0;
      await refresh();
      text("play-hint", `热重载完成：已加载 ${res.policies.length} 个策略` + (Object.keys(res.policy_errors || {}).length ? "（存在加载失败项，见下方）" : "。"));
    } catch (error) { showError(error); }
    finally { policyBusy = false; renderControls(); }
  });
}
if (element("play-delete")) {
  element("play-delete").addEventListener("click", async () => {
    const name = element("play-policy").value;
    if (!name || policyBusy || state?.mode !== "disarmed") return;
    if (!window.confirm(`确认删除板端策略 “${name}”？该目录将从板端永久移除。`)) return;
    policyBusy = true;
    renderControls();
    try {
      await api("policies/delete", {name}, POLICY_API_TIMEOUT_MS);
      errorUntil = 0;
      await refresh();
    } catch (error) { showError(error); }
    finally { policyBusy = false; renderControls(); }
  });
}
element("enter-cal").addEventListener("click", () => setMode("calibrate"));
element("gain-read-group").addEventListener("click", () => gainGroup("gains_read"));
// Bus scan: the runtime chains the MCU requests; progress and results arrive with every status poll.
element("id-scan").addEventListener("click", async () => {
  if (!serviceReady()) return;
  serviceBusy = true;
  renderControls();
  try {
    await api("servo/scan", {});
    text("id-result", "正在扫描总线 ID 0–253（只读，不改变力矩）…");
    await refresh();
  } catch (error) { showError(error); }
  finally { serviceBusy = false; renderControls(); }
});
// Servo ID write: persistent, so ask once per write even inside the acknowledged calibration session.
element("id-write").addEventListener("click", async () => {
  if (element("id-source").value === "") { showError(new Error("请先扫描总线，再从列表中选择要改写的舵机")); return; }
  const sourceId = Number(element("id-source").value);
  const index = Number(element("id-joint").value);
  const [low, high] = SERVO_ID_RANGE;
  if (!Number.isInteger(sourceId) || sourceId < low || sourceId > high) { showError(new Error(`舵机 ID 必须是 ${low}–${high} 的整数`)); return; }
  const scanned = state.servo_scan?.found?.find((entry) => entry.id === sourceId);
  if (scanned?.shared) { showError(new Error(`ID ${sourceId} 上有多个舵机，无法单独改写；请只保留一个舵机再扫描`)); return; }
  const name = state.joints[index], targetId = state.ids[index];
  if (sourceId === targetId) { showError(new Error(`该舵机已经是 ${name} 的 ID ${targetId}`)); return; }
  const owner = state.ids.indexOf(sourceId);
  const ownerOnline = owner >= 0 && Boolean((state.mask ?? 0) & (1 << owner));
  const warning = ownerOnline ? `\n\n注意：ID ${sourceId} 现在是在线关节 ${state.joints[owner]}，改写后它会离线。` +
    "可以先用手转动这个舵机，在关节表里确认角度跟着变的是这个关节。" : "";
  const dialog = element("id-confirm");
  const generation = calibrationGeneration;
  text("id-question", `把总线上 ID ${sourceId} 的舵机永久改为 ${name} 的 ID ${targetId}？${warning}`);
  dialog.returnValue = "cancel";
  dialog.querySelector("form").onsubmit = async (event) => {
    event.preventDefault();
    const write = dialog.open && event.submitter?.value === "write";
    dialog.close();
    if (!write || generation !== calibrationGeneration || !serviceReady() ||
        element("id-write").disabled || element("id-source").value !== String(sourceId) ||
        element("id-joint").value !== String(index)) return;
    const sequence = await servo("set_id", index, {source_id: sourceId});
    if (sequence !== null) text("id-result", `改 ID 操作 ${sequence} 已提交：${sourceId} → ${targetId}（${name}），等待硬件确认。`);
  };
  dialog.showModal();
});
element("id-reset").addEventListener("click", () => {
  if (!serviceReady()) return;
  const sourceId = Number(element("id-source").value);
  const [low, high] = SERVO_ID_RANGE;
  if (!Number.isInteger(sourceId) || sourceId < low || sourceId > high) {
    showError(new Error(`舵机 ID 必须是 ${low}–${high} 的整数`));
    return;
  }
  const scanned = state.servo_scan?.found?.find((entry) => entry.id === sourceId);
  if (!scanned) { showError(new Error(`扫描结果里没有 ID ${sourceId} 的舵机，请重新扫描`)); return; }
  if (scanned.shared) { showError(new Error(`ID ${sourceId} 上有多个舵机，无法单独复位；请只保留一个舵机再扫描`)); return; }
  if (state.held_joints?.length) { showError(new Error("请先退出校准并卸力，再尝试复位舵机")); return; }
  const owner = state.ids.indexOf(sourceId);
  const ownerOnline = owner >= 0 && Boolean((state.mask ?? 0) & (1 << owner));
  const warning = ownerOnline ? `\n\n注意：ID ${sourceId} 现在是关节 ${state.joints[owner]}，恢复出厂后它可能离线，ID/波特率/中位/增益都可能回到默认值。` : "";
  const dialog = element("id-reset-confirm");
  const generation = calibrationGeneration;
  text("id-reset-question", `向 ID ${sourceId} 的舵机发送恢复出厂指令？\n\n该操作不可撤销，可能把 ID、波特率、中位、增益和位置偏移恢复为出厂默认值。完成后必须重新扫描总线。${warning}`);
  dialog.returnValue = "cancel";
  dialog.querySelector("form").onsubmit = async (event) => {
    event.preventDefault();
    const run = dialog.open && event.submitter?.value === "reset";
    dialog.close();
    if (!run || generation !== calibrationGeneration || !serviceReady() ||
        element("id-reset").disabled || element("id-source").value !== String(sourceId)) return;
    const sequence = await servo("reset", 0, { source_id: sourceId });
    if (sequence === null) return;
    text("id-result", `复位操作 ${sequence} 已提交：ID ${sourceId}，等待硬件确认。`);
    const reply = await waitForReply(sequence, "reset");
    if (!reply) {
      showError(new Error("复位操作未收到硬件回复，请检查连接后重新扫描"));
      return;
    }
    if (reply.error) { text("id-result", serviceReplyText(reply)); return; }
    text("id-result", serviceReplyText(reply));
    // The reset instruction can reboot the servo; leave it time before the read-only rescan.
    await new Promise((resolve) => setTimeout(resolve, 500));
    if (generation !== calibrationGeneration || state?.mode !== "calibrate" || !serviceReady()) return;
    try {
      await api("servo/scan", {});
      text("id-result", "复位指令已发送；正在重新扫描总线 ID 0–253（只读）…");
      await refresh();
    } catch (error) { showError(error); }
  };
  dialog.showModal();
});
element("gain-write-group").addEventListener("click", () => gainGroup("gains_write"));
element("id-source").addEventListener("change", () => renderControls());
element("exit-cal").addEventListener("click", () => setMode("disarmed"));
element("zero-command").addEventListener("click", () => clearInput());
element("speed").addEventListener("input", () => {
  text("speed-value", speedLabel());
  heartbeat();
});
element("chart-joint").addEventListener("change", () => { history = []; if (state) drawChart(); });
element("joint-group").addEventListener("change", () => {
  const group = element("joint-group").value;
  document.querySelectorAll("#servo-list tr").forEach((row) => { row.hidden = group !== "all" && row.dataset.group !== group; });
});
// Multi-orientation accelerometer calibration card (POST /api/imu/accel-calibrate).
const ACCEL_CAL_ACTIONS = ["start", "capture", "undo", "solve", "cancel"];
const ACCEL_CAL_AXES = ["x", "y", "z"];
const ACCEL_CAL_POLICY_MODES = ["walk", "play"];  // Mirrors runtime.POLICY_MODES: calibration refused there.
const ACCEL_CAL_VALUE_DIGITS = 4;      // Offset / scale / residual display precision.
const ACCEL_CAL_COVERAGE_DIGITS = 2;   // Per-axis coverage range display precision (g).
const ACCEL_CAL_STATE_NAMES = {uncalibrated: "未标定（零偏 0、比例 1）", loaded: "已加载标定文件", complete: "标定成功，已写入并应用"};

function accelCalVector(values) {
  return Array.isArray(values) ? values.map((value) => Number(value).toFixed(ACCEL_CAL_VALUE_DIGITS)).join(" / ") : "—";
}

function accelCalNumber(value) {
  return Number(value).toFixed(ACCEL_CAL_VALUE_DIGITS);
}

function renderAccelCalibration() {
  const accelCal = state.accel_calibration;
  if (!accelCal) {
    text("accel-cal-state", "当前服务不支持加速度计标定，请更新服务");
    for (const action of ACCEL_CAL_ACTIONS) element(`accel-cal-${action}`).disabled = true;
    return;
  }
  const session = accelCal.session || {};
  const poses = session.poses || [];
  const missing = session.missing || [];
  let line = ACCEL_CAL_STATE_NAMES[accelCal.state] || accelCal.state;
  if (session.active) {
    line += session.collecting ? ` · 正在采集，请保持不动（${session.samples} 个样本）`
      : ` · 标定进行中：已采 ${poses.length}/${session.min_poses} 个朝向` + (missing.length ? `，还缺 ${missing.join(" ")}` : "，覆盖已满足");
  }
  if (accelCal.error) line += " · " + accelCal.error;
  text("accel-cal-state", line);
  const coverage = session.coverage || {};
  const coverageText = ACCEL_CAL_AXES.map((axis) => {
    const range = coverage[axis];
    return `${axis}: ${range && range[0] !== null ? range[0].toFixed(ACCEL_CAL_COVERAGE_DIGITS) + " ~ " + range[1].toFixed(ACCEL_CAL_COVERAGE_DIGITS) : "—"}`;
  }).join(" · ");
  const rows = [["已应用零偏 offset (g)", accelCalVector(accelCal.offset_g)], ["已应用比例 scale", accelCalVector(accelCal.scale)],
    ["标定时间", accelCal.calibrated_at || "—"]];
  const result = accelCal.result;
  if (result) {
    rows.push(["上次拟合残差 rms / 最大 (g)", `${accelCalNumber(result.residual_rms_g)} / ${accelCalNumber(result.residual_max_g)}`
      + (result.residual_rms_raw_g !== undefined ? ` · 不校正时 ${accelCalNumber(result.residual_rms_raw_g)}` : "")
      + (result.rejected ? " · 已拒绝" : "")]);
  }
  if (session.active) {
    rows.push(["各轴覆盖范围 (g)", coverageText]);
    poses.forEach((pose, index) => rows.push([`朝向 ${index + 1}`,
      `${accelCalVector(pose.acc_g)} · 模长 ${accelCalNumber(pose.norm_g)} g · 波动 ${accelCalNumber(pose.acc_std_g)} g`]));
  }
  detailList("accel-cal-detail", rows);
  const policyRunning = ACCEL_CAL_POLICY_MODES.includes(state.mode);
  element("accel-cal-start").disabled = policyRunning || session.collecting;
  element("accel-cal-capture").disabled = policyRunning || !session.active || session.collecting || !state.imu_sample_fresh;
  element("accel-cal-undo").disabled = policyRunning || !session.active || session.collecting || !poses.length;
  element("accel-cal-solve").disabled = policyRunning || !session.ready;
  element("accel-cal-cancel").disabled = !session.active;
}

for (const action of ACCEL_CAL_ACTIONS) {
  element(`accel-cal-${action}`).addEventListener("click", async () => {
    if (action === "start" && state?.accel_calibration?.session?.active && !confirm("放弃当前已采集的朝向，重新开始？")) return;
    try { await api("imu/accel-calibrate", {action}); }
    catch (error) { showError(error); }
  });
}

for (const action of ["start", "cancel"]) {
  element(`gyro-cal-${action}`).addEventListener("click", async () => {
    try { await api("imu/calibrate", {action}); }
    catch (error) { showError(error); }
  });
}


element("capture-enabled").addEventListener("change", async (event) => {
  const enabled = event.target.checked;
  captureBusy = true;
  try {
    await api("capture", enabled
      ? {enabled: true, profile: element("capture-profile").value, duration_s: Number(element("capture-duration").value)}
      : {enabled: false});
  } catch (error) {
    event.target.checked = !enabled;
    showError(error);
  } finally {
    captureBusy = false;
  }
  refresh();
});
element("capture-download").addEventListener("click", () => {
  // Let the browser stream the finished file; never buffer a capture in page memory.
  const link = document.createElement("a");
  link.href = "/api/capture/download";
  link.download = `mozi-capture-${state?.capture?.session_id || "session"}.jsonl`;
  link.click();
});
element("export-status").addEventListener("click", async () => {
  if (!state) return;
  let report = state;
  try { report = await api("diagnostics"); }
  catch (error) { showError(new Error(`完整日志导出失败，仅保存最近状态：${error.message}`)); }
  const url = URL.createObjectURL(new Blob([JSON.stringify({exported_at: new Date().toISOString(), ...report}, null, 2)], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "mozi-diagnostics.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), API_TIMEOUT_MS);
});
document.querySelectorAll("[data-axis]").forEach((button) => {
  button.addEventListener("pointerdown", (event) => {
    if (!canMove() || (event.pointerType === "mouse" && event.button !== 0)) return;
    event.preventDefault();
    button.setPointerCapture(event.pointerId);
    heldInputs.set(`pointer-${event.pointerId}`, [button.dataset.axis, Number(button.dataset.value)]);
    button.classList.add("pressed");
    heartbeat();
  });
  for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) button.addEventListener(name, (event) => {
    heldInputs.delete(`pointer-${event.pointerId}`);
    button.classList.remove("pressed");
    heartbeat();
  });
});
window.addEventListener("keydown", (event) => {
  // Emergency stop remains available on every panel, including focused form fields.
  if (event.key === "Escape") { event.preventDefault(); setMode("disarmed"); return; }
  if (event.repeat || event.ctrlKey || event.metaKey || event.altKey || event.target.matches("input, select, textarea, [contenteditable]")) return;
  const key = event.key.toLowerCase();
  if (!KEY_BINDINGS[key] || !canMove()) return;
  event.preventDefault();
  heldInputs.set(`key-${key}`, KEY_BINDINGS[key]);
  heartbeat();
});
window.addEventListener("keyup", (event) => {
  const key = event.key.toLowerCase();
  if (heldInputs.delete(`key-${key}`)) heartbeat();
});
function releaseControls() {
  clearInput();
}
window.addEventListener("blur", releaseControls);
document.addEventListener("visibilitychange", releaseControls);
window.addEventListener("pagehide", () => {
  clearInput(false);
  if (state?.mode === "calibrate") navigator.sendBeacon("/api/mode", new Blob([JSON.stringify({mode: "disarmed"})], {type: "application/json"}));
});
// Keep release-to-zero behavior; allow the exact 1/7 normalized slider value.
element("speed").step = "any";
element("speed").value = String(DEFAULT_FORWARD_MPS / DEFAULT_SPEED_VX_MAX_MPS);
text("speed-value", speedLabel());
renderControls();
async function statusLoop() {
  await refresh();
  setTimeout(statusLoop, inMotionMode() ? STATUS_POLL_MOTION_MS : STATUS_POLL_MS);
}
setInterval(heartbeat, HEARTBEAT_MS);
statusLoop();
