"use strict";

const token = document.querySelector('meta[name="orchestrator-token"]').content;
const $ = (id) => document.getElementById(id);
let episode = null;
let locked = false;
let stopQueued = false;
let pollTimer;
let selected = null;
let graspFilter = "generator";
let graspOrbit = null;

const graspFilterLabels = {
  all: "All grasps",
  generator: "Passed grasp generator",
  successful: "Successful grasps",
};

const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[c]));
const numbers = (row, digits = 1) => row.map((value) => Number(value).toFixed(digits)).join(", ");
const imageUrl = (name) => "/api/episode/" + episode.id + "/images/" + name.split("/").map(encodeURIComponent).join("/");
const live = () => episode?.delta_model.backend === "live";
const closed = () => ["complete", "abandoned"].includes(episode?.stage);
const button = (label, action = "advance", style = "") =>
  '<button data-command="' + action + '" class="' + style + '">' + escapeHtml(label) + "</button>";

async function api(path, body) {
  const response = await fetch(path, body ? {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Orchestrator-Token": token},
    body: JSON.stringify(body),
  } : undefined);
  const result = await response.json();
  if (!response.ok) throw Error(result.error || result.detail || response.statusText);
  return result;
}

function showError(error) {
  $("error").textContent = error?.message || "";
  $("error").hidden = !error;
}

async function loadSetup() {
  const data = await api("/api/setup");
  fill("workspace", data.entries, "Choose a workspace");
  fill("scene", [], "Choose a scene");
  $("directions").innerHTML = Object.entries(data.directions)
    .map(([name, axis]) => "<span>" + escapeHtml(name + " (" + numbers(axis, 0) + ")") + "</span>").join("");
}

function fill(id, entries, placeholder) {
  $(id).replaceChildren(new Option(placeholder, ""));
  for (const row of entries) {
    const when = row.created_at ? " · " + row.created_at.slice(0, 16).replace("T", " ") : "";
    $(id).add(new Option(row.name + when, row.id));
  }
}

async function request(command, extra = {}) {
  if (locked || !episode) return;
  locked = true;
  clearTimeout(pollTimer);
  showError(null);
  try {
    episode = await api("/api/episode/actions", {
      id: episode.id, revision: episode.revision, command, ...extra,
    });
  } catch (error) {
    showError(error);
    try { episode = await api("/api/episode"); } catch { /* Still show the last known state. */ }
  } finally {
    locked = false;
    render();
    if (stopQueued) {
      stopQueued = false;
      if (episode && !closed() && episode.stage !== "halted") request("stop");
    }
  }
}

function photos(items, masks = []) {
  return '<div class="photo-grid">' + (items || []).map((item) => {
    const mask = masks.find((row) => row.camera_id === item.camera_id);
    return '<figure><div class="image"><img alt="Camera ' + escapeHtml(item.camera_id)
      + '" src="' + imageUrl(item.file) + '">'
      + (mask ? '<img class="mask" alt="Target segmentation mask" src="'
          + imageUrl(mask.file) + '">' : "") + "</div><figcaption>Camera "
      + escapeHtml(item.camera_id) + "</figcaption></figure>";
  }).join("") + "</div>";
}

const confirmLive = () => live()
  ? '<label class="check"><input type="checkbox" id="reviewed"> I inspected the workcell and approve this live command.</label>'
  : "";
const advance = (label) => '<div class="controls">' + button(label) + "</div>";

function render() {
  $("setup").hidden = !!episode && !closed();
  $("episode").hidden = !episode;
  $("stop").hidden = !episode || closed() || episode.stage === "halted";
  $("mode").textContent = episode ? (live() ? "Live controller" : "Simulated controller") : "";
  if (!episode) return;
  if (episode.stage !== "review_grasps") {
    selected = null;
    graspOrbit = null;
  }
  const step = episode.actions[episode.action_index];
  $("sequence").innerHTML = "<h2>" + escapeHtml(episode.scene_name) + '</h2><p class="muted">'
    + escapeHtml(episode.workspace_name) + '</p><ol class="steps">'
    + episode.actions.map((item, index) => '<li class="'
      + (index === episode.action_index && episode.stage !== "complete" ? "current"
        : index < episode.action_index || episode.stage === "complete" ? "done" : "")
      + '">' + (item.action === "grasp" ? "Retrieve " : "Move ") + "ID " + item.object_id
      + " · " + escapeHtml(item.direction) + "</li>").join("") + "</ol>";
  const review = stageView(step);
  const message = episode.message ? '<p id="episode-message" class="notice' + (episode.stage === "review_grasps" ? ' error' : '')
    + '" role="status">' + escapeHtml(episode.message) + "</p>" : "";
  const overridden = episode.selected && episode.grasp?.overridden_rejections;
  const graspNotice = overridden?.length ? '<p class="notice">Rejected grasp ' + escapeHtml(episode.selected)
    + ' selected by override. ' + escapeHtml(overridden.join(" · ")) + '</p>' : '';
  const swapNotice = episode.selected && episode.grasp?.fingers_swapped
    ? '<p class="notice">This plan swaps the finger assignments.</p>' : '';
  const profileNotice = episode.selected && episode.grasp?.orientation_profile
    ? '<p class="notice">Grasp orientation profile · ' + escapeHtml(profileLabel(episode.grasp.orientation_profile, episode.grasp.angles)) + '</p>' : '';
  const server = episode.delta_model.calibration;
  const localShaft = episode.local_shaft_reference_deg ?? server.spin_reference_deg;
  const localSign = episode.local_shaft_sign ?? server.spin_sign;
  const shaftNotice = !closed() && (localShaft !== server.spin_reference_deg || localSign !== server.spin_sign)
    ? '<p class="notice">Temporary coordinator shaft calibration · ' + escapeHtml(localShaft)
      + '° reference · sign ' + escapeHtml(localSign) + '</p>' : '';
  $("review").innerHTML = "<h1>" + escapeHtml(review.title) + "</h1>" + message + kinectRecovery() + graspNotice + swapNotice
    + profileNotice + shaftNotice + review.html + revertMotionControls()
    + (closed() ? "" : '<details><summary>End this episode</summary>'
      + '<label class="check"><input type="checkbox" id="abandon-okay"> I inspected the workcell and confirmed the robot state.</label>'
      + button("Abandon episode", "abandon", "secondary") + "</details>");
  renderCanvas();
  updateGraspSelection();
  bindPlacement();
  clearTimeout(pollTimer);
  if ((episode.job && !episode.poll_paused && (episode.job.id || !episode.message))
      || ["generating", "robot_pending"].includes(episode.stage) && !episode.message) {
    pollTimer = setTimeout(() => request("poll"), 1250);
  }
}

function stageView(step) {
  const result = (title, html) => ({title, html});
  if (episode.adjustment_draft) {
    return result("Review proposed adjustment", motionView(episode.adjustment_draft.path)
      + '<p class="muted">Apply the adjustment to update the plan. Each motion has a separate approval.</p>'
      + '<div class="controls">' + button("Apply adjustment", "apply_adjustment")
      + button("Discard adjustment", "discard_adjustment", "secondary") + "</div>");
  }
  if (episode.job) {
    return result("Kinect job", '<p class="muted">' + escapeHtml(episode.job.action) + "</p>"
      + '<div class="controls">' + button("Check progress", "poll", "secondary")
      + "</div>" + (!episode.job.id && episode.message
        ? '<label class="check"><input type="checkbox" id="kinect-idle-reviewed"> I checked that Kinect has no matching job in progress.</label>'
          + button("Resolve missing submission", "retry_missing", "secondary") : ""));
  }
  switch (episode.stage) {
    case "connect_episode":
      return result("Connect to the saved scene", advance("Create episode in Kinect"));
    case "setup_home":
      return result("Review the episode home pose", '<p>Home TCP ' + numbers(episode.settings.staging_mm)
        + ' mm. Perpendicular tilt ' + Number(episode.delta_model.calibration.tilt_zero_deg).toFixed(1)
        + '°, shaft 90°, upper mount 180°.</p>' + advance("Plan return to home"));
    case "start_capture":
      return result("Start a fresh capture", "<p>Check that the scene and cameras are stationary.</p>"
        + advance("Start capture sequence"));
    case "capture": {
      const camera = episode.camera_ids[episode.capture_index];
      return result("Capture camera " + camera, "<p>Confirm this camera is connected and the scene is stationary.</p>"
        + advance("Capture view"));
    }
    case "review_view":
      return result("Review camera " + episode.pending_photo.camera_id, photos([episode.pending_photo])
        + '<div class="controls">' + button("Accept view") + button("Capture again", "recapture_view", "secondary") + "</div>");
    case "finish_scene":
      return result("Save the approved views", photos(episode.photos) + advance("Save raw scene"));
    case "archive_observation":
      return result("Export the captured robot-frame scene", advance("Retry cloud export"));
    case "review_scene":
      return result(episode.removed_id ? "Verify removal and scene stability" : "Compare the fresh and initial scenes",
        '<h2>Before</h2>' + photos(episode.previous_photos) + '<h2>Fresh capture</h2>' + photos(episode.photos)
        + '<div class="controls">' + button(episode.removed_id ? "Confirm removal and unchanged neighbors" : "Confirm scene unchanged")
        + button("Repeat capture", "recapture_scene", "secondary")
        + (episode.removed_id ? button("Mark scene disturbance", "mark_failure", "danger") : "") + "</div>");
    case "refresh_masks":
      return result("Refresh masks for ID " + step.object_id, '<div class="controls">' + button("Refresh with SAM")
        + button("Load masks saved in Kinect", "reload_masks", "secondary") + "</div>");
    case "review_masks": {
      const skipped = (episode.mask_report?.skipped || []).filter(row =>
        !episode.masks.some(mask => mask.camera_id === row.camera_id));
      return result("Review masks for ID " + step.object_id,
        photos(episode.photos, episode.masks) + (skipped.length
          ? '<p class="muted">Skipped cameras ' + escapeHtml(skipped.map(row => row.camera_id).join(", ")) + ".</p>" : "")
        + '<div class="controls">' + (episode.masks.length ? button("Accept masks and extract cloud") : "")
        + button("Reload corrected masks from Kinect", "reload_masks", "secondary")
        + button("Refresh again", "refresh_masks", "secondary") + "</div>");
    }
    case "review_cloud":
      return result("Review the robot-frame target cloud",
        '<p class="muted">' + episode.cloud.count + ' filtered target points. Drag to orbit.</p><canvas id="view3d" aria-label="Target and surrounding point cloud"></canvas>'
        + surroundingPointsControl()
        + '<div class="controls">' + button("Accept cloud and generate grasps")
        + button("Return to masks", "edit_masks", "secondary") + "</div>");
    case "generating":
      return result("Generating grasps", '<p class="muted">Running the grasp worker for this cloud.</p>' + button("Check progress", "poll", "secondary"));
    case "review_grasps":
      return result("Review grasp candidates", graspView(step));
    case "motion_queue":
      return result(episode.queue[0].label, '<p class="muted">' + (episode.queue[0].body
        ? "Prepare the compensated motion from the current controller state." : "Review the finger command before sending it.")
        + "</p>" + advance("Prepare review"));
    case "review_motion":
      return result(episode.queue[0].label, motionView(episode.path)
        + (episode.motion_revert ? "" : jogControls(episode.after_queue === "close_ready", true))
        + confirmLive() + '<div class="controls">' + button("Approve and execute", "execute")
        + button("Discard preview", "reprepare", "secondary") + "</div>"
        + (episode.message ? '<details><summary>Recover after a manual adjustment</summary>' + motionRecovery() + '</details>' : ""));
    case "review_fingers":
      return result(episode.queue[0].label, confirmLive() + button("Approve finger command", "execute") + fingerRecovery());
    case "recover_fingers":
      return result("Recover the finger command", fingerRecovery(true));
    case "recover_motion":
      return result("Recover the interrupted motion", motionRecovery());
    case "robot_pending":
      return result("Waiting for the controller", '<p class="muted">Request '
        + escapeHtml(episode.command.id) + "</p>" + button("Check controller status", "poll", "secondary")
        + (episode.operation ? "<details><summary>Controller result</summary><pre>"
          + escapeHtml(JSON.stringify(episode.operation, null, 2)) + "</pre></details>" : "")
        + (episode.command.previous_stage === "review_fingers" ? fingerRecovery() : ""));
    case "close_ready":
      return result("Inspect the final grasp position",
        '<p>Open fingers are at the reviewed position. Use relative robot-frame jogs if you need to adjust.</p>'
        + jogControls(true, false) + '<div class="controls">'
        + button("Review finger closure") + "</div>");
    case "inspect_grasp":
      return result("Confirm the object is held", '<div class="controls">'
        + button("Confirm grip and plan retreat") + button("Mark grasp failed", "mark_failure", "danger") + "</div>" + fingerRecovery());
    case "capture_placement":
    case "choose_placement":
      return result("Choose where to place ID " + step.object_id, placementView());
    case "inspect_release":
      return result("Confirm the object is released", '<div class="controls">'
        + button("Confirm release and plan return") + button("Mark release failed", "mark_failure", "danger") + "</div>" + fingerRecovery());
    case "removed":
    case "target_held":
      return result("Capture the scene after the action", advance("Start verification capture"));
    case "complete":
      return result("Episode complete", photos(episode.photos));
    case "halted":
      return result("Episode halted", "<p>Inspect the devices in the standalone Delta panel.</p>");
    default:
      return result("Episode abandoned", "");
  }
}

function revertMotionControls() {
  if (episode.job || episode.adjustment_draft) return "";
  const stage = episode.stage;
  const revert = episode.motion_revert;
  if (revert) {
    if (!["motion_queue", "review_motion"].includes(stage)) return "";
    return '<p class="notice">Returning to the pose before ' + escapeHtml(revert.label) + '.</p>'
      + (!revert.started ? '<div class="controls">' + button("Cancel revert", "cancel_revert", "secondary") + '</div>' : "");
  }
  if (!["motion_queue", "review_motion", "review_fingers", "close_ready", "capture_placement",
    "choose_placement", "removed", "target_held", "start_capture"].includes(stage)) return "";
  const previous = episode.motion_history?.at(-1);
  return previous ? '<div class="controls">' + button("Preview revert of last move", "preview_revert", "secondary")
    + '</div><p class="muted">Last move · ' + escapeHtml(previous.label) + '</p>' : "";
}

function motionView(path) {
  const poseRow = (label, sample) => {
    const { tilt_deg, spin_deg, base_rotation_deg } = sample.orientation;
    const cells = [...sample.tcp_mm, tilt_deg, spin_deg, base_rotation_deg];
    return '<tr><th scope="row">' + label + '</th>'
      + cells.map(value => '<td>' + value.toFixed(1) + '</td>').join("")
      + '<td>' + numbers(sample.downward_reference_mm) + '</td></tr>';
  };
  const final = path.at(-1);
  return '<div class="pose-table"><table aria-label="Planned robot poses"><thead><tr>'
    + ['Pose', 'X (mm)', 'Y (mm)', 'Z (mm)', 'Tilt (°)', 'Shaft (°)', 'Upper mount (°)', 'Delta reference (mm)']
      .map(label => '<th scope="col">' + label + '</th>').join('')
    + '</tr></thead><tbody>' + poseRow("Start", path[0]) + poseRow("End", final) + '</tbody></table></div>'
    + '<canvas id="view3d" aria-label="Animated planned TCP and gripper trajectory"></canvas>'
    + '<div class="motion-playback"><button type="button" class="secondary" id="motion-play">Play</button>'
    + '<input id="motion-time" type="range" min="0" max="' + final.time_s + '" step="any" value="0" aria-label="Planned motion time">'
    + '<output id="motion-clock" for="motion-time"></output></div>'
    + '<p class="muted" id="motion-segment" hidden></p>'
    + '<p class="muted">The white TCP dot follows the amber path, and blue and green mark the fingers. Drag to orbit or scrub through planned time. Full Delta-link and carried-object collision checks are pending.</p>';
}

function jogControls(wrist, preview) {
  const fields = [["x", "ΔX (mm)"], ["y", "ΔY (mm)"], ["z", "ΔZ (mm)"]];
  if (wrist) fields.push(["tilt", "ΔTilt (°)"], ["shaft", "ΔShaft (°)"], ["upper", "ΔUpper mount (°)"]);
  const note = preview ? (wrist ? "Offsets apply to this approach and the remaining grasp waypoints. +Z moves up."
    : "XYZ offsets apply to this waypoint. +Z moves up.") : "Offsets are relative to the current pose. +Z moves up.";
  return '<details><summary>Adjust position' + (wrist ? ' or wrist' : '') + '</summary><p class="muted">' + note
    + '</p><div class="jog">' + fields.map(([id, label]) => '<label>' + label
      + '<input type="number" step="0.1" id="jog-' + id + '" value="0"></label>').join("")
    + '</div><div class="controls">' + button("Preview adjustment", "jog", "secondary") + '</div></details>';
}

function fingerRecovery(open = false) {
  const pose = episode.expected_pose;
  if (!pose) return "";
  return '<details' + (open ? ' open' : '') + '><summary>Recover or retry fingers</summary>'
    + '<p>Inspect the fingers. If needed, reconnect and reference the hand in the Delta panel, then restore the saved pose before returning here.</p>'
    + '<p class="muted">Saved TCP ' + numbers(pose.tcp, 3) + ' mm · Tilt '
    + pose.angles.tilt_deg.toFixed(3) + '° · Shaft ' + pose.angles.spin_deg.toFixed(3)
    + '° · Upper ' + pose.angles.base_rotation_deg.toFixed(3) + '°</p>'
    + '<label class="check"><input type="checkbox" id="finger-recovery-reviewed"> I inspected the hand and confirmed the saved pose.</label>'
    + button("Review finger retry", "retry_fingers", "secondary")
    + (open ? '<label class="check"><input type="checkbox" id="finger-skip-reviewed"> I verified the saved pose and that the fingers are already '
      + (episode.finger === "open" ? "open" : "closed") + ' as intended.</label>'
      + button("Skip verified finger command", "skip_fingers", "secondary")
      + (episode.command ? '<div class="controls">' + button("Check controller status", "poll", "secondary") + '</div>' : "") : "")
    + '</details>';
}

function motionRecovery() {
  const preview = episode.preview;
  const angles = (pose) => numbers([pose.tilt_deg, pose.spin_deg, pose.base_rotation_deg], 3);
  return '<p><strong>' + escapeHtml(episode.queue[0].label) + '</strong></p>'
    + '<p class="muted">Restore controller readiness in the Delta panel and inspect the arm, fingers, and scene.</p>'
    + '<p class="muted">Reviewed endpoint TCP ' + numbers(preview.target_tcp_mm, 3)
    + ' mm · Tilt / shaft / upper ' + angles(preview.target_hand_local) + '°</p>'
    + '<label class="check"><input type="checkbox" id="motion-recovery-reviewed"> I verified the current robot pose, object, and clearance for a new preview.</label>'
    + button("Preview motion retry", "retry_motion")
    + '<label class="check"><input type="checkbox" id="motion-skip-reviewed"> I verified that the robot is already at the reviewed endpoint and the scene is ready for the next step.</label>'
    + button("Skip verified motion", "skip_motion", "secondary")
    + (episode.command ? '<div class="controls">' + button("Check controller status", "poll", "secondary") + '</div>' : "")
    + (episode.operation ? '<details><summary>Controller result</summary><pre>'
      + escapeHtml(JSON.stringify(episode.operation, null, 2)) + '</pre></details>' : "");
}

function kinectRecovery() {
  const action = episode.kinect_recovery?.action;
  if (!action || closed() || episode.stage === "halted") return "";
  const alternatives = {
    "capture": "Use view captured in Kinect",
    "finish-scene": "Use scene saved in Kinect",
    "episode-masks": "Skip refresh and load saved masks",
  };
  return '<div class="controls">' + button("Retry Kinect command", "retry_kinect")
    + (alternatives[action] ? button(alternatives[action], "use_kinect_result", "secondary") : "") + '</div>';
}

function placementView() {
  const view = episode.placement_view;
  const point = episode.placement_point;
  const currentCamera = view?.camera_id || episode.placement_camera || episode.camera_ids[0];
  const cameras = episode.camera_ids.map((camera) => '<option value="' + escapeHtml(camera) + '"'
    + (camera === currentCamera ? ' selected' : '') + '>Camera ' + escapeHtml(camera) + '</option>').join("");
  const controls = '<label>Camera<select id="placement-camera">' + cameras + '</select></label>'
    + button(view ? "Capture a new placement view" : "Capture placement view", "capture_placement", "secondary");
  if (!view) return '<p>Choose a camera with a clear view of the placement area.</p>' + controls;
  return controls + '<p>Click the center of a clear spot on the floor. Kinect measures the surface at that pixel.</p>'
    + '<div class="placement-image"><img id="placement-image" src="' + imageUrl(view.file)
    + '" alt="Placement view from camera ' + escapeHtml(view.camera_id) + '"><span id="placement-marker" hidden></span></div>'
    + (point ? '<div class="metrics"><span>Measured surface ' + numbers(point.surface_mm) + ' mm</span>'
      + '<span id="release-coordinates"></span></div><label>Release height above the point (mm)'
      + '<input id="placement-offset" type="number" min="0" step="any" value="'
      + episode.settings.placement_offset_mm + '"></label><p class="muted">Height is measured to the grasp center. Account for how far the object extends below the fingers.</p>'
      + '<label class="check"><input type="checkbox" id="reviewed"> I verified that the point and the area around it are clear.</label>'
      + button("Plan perpendicular placement", "plan_placement") : "");
}

function bindPlacement() {
  const image = $("placement-image");
  if (!image) return;
  const view = episode.placement_view;
  const [width, height] = view.rgb_size;
  image.addEventListener("click", (event) => {
    const rect = image.getBoundingClientRect();
    const u = Math.min(width - 1, Math.max(0, Math.floor(width * (event.clientX - rect.left) / rect.width)));
    const v = Math.min(height - 1, Math.max(0, Math.floor(height * (event.clientY - rect.top) / rect.height)));
    request("placement_pixel", {capture_id: view.capture_id, pixel: [u, v]});
  });
  if (!episode.placement_point) return;
  const point = episode.placement_point;
  const marker = $("placement-marker");
  marker.style.left = 100 * (point.pixel[0] + 0.5) / width + "%";
  marker.style.top = 100 * (point.pixel[1] + 0.5) / height + "%";
  marker.hidden = false;
  const offset = $("placement-offset");
  const update = () => {
    const up = episode.settings.table_up;
    const length = Math.hypot(...up);
    const tcp = point.surface_mm.map((value, i) => value + offset.valueAsNumber * up[i] / length);
    $("release-coordinates").textContent = offset.validity.valid && Number.isFinite(offset.valueAsNumber)
      ? "Release TCP " + numbers(tcp) + " mm" : "Enter a valid release height";
  };
  offset.oninput = update;
  update();
}

function surroundingPointsControl() {
  return episode.cloud?.context?.length
    ? '<label class="check"><input type="checkbox" id="show-scene-context"> Show surrounding points</label>'
    : '';
}

function graspRejections(candidate) {
  return candidate.rejection_reasons?.join(" · ") || "Candidate failed the grasp checks.";
}

function graspGroups() {
  const all = episode.candidates;
  return {
    all,
    generator: all.filter((candidate) => !candidate.generator_rejection),
    successful: all.filter((candidate) => candidate.available),
  };
}

function profileLabel(name, angles = episode.grasp_profiles?.[name]) {
  const [direction, upper] = name.split("_");
  const label = direction[0].toUpperCase() + direction.slice(1);
  return upper ? label + " (" + (angles?.base_rotation_deg ?? upper) + "°)" : label;
}

function graspProfiles() {
  const profiles = episode.grasp_profiles;
  if (!profiles) return "";
  const active = episode.grasp_profile || "none";
  const angles = profiles[active];
  return '<fieldset id="grasp-profiles"><legend>Grasp orientation profile</legend><div class="profile-options">'
    + ["none", ...Object.keys(profiles)].map((name) => '<label><input type="radio" name="grasp-profile" value="'
      + escapeHtml(name) + '"' + (name === active ? " checked" : "") + '> ' + escapeHtml(profileLabel(name)) + '</label>').join("")
    + '</div><p id="grasp-profile-status" class="muted" role="status">'
    + (angles ? escapeHtml("Tilt " + Number(angles.tilt_deg.toFixed(3)) + "° · Shaft " + angles.spin_deg
      + "° · Upper mount " + angles.base_rotation_deg + "°")
      : "Use the generated orientations and the plan’s approach direction.")
    + "</p></fieldset>";
}

function graspView(step) {
  const groups = graspGroups();
  const candidates = groups[graspFilter];
  if (!candidates.some((item) => item.id === selected)) {
    selected = candidates.find((item) => item.available
      || (item.clearance_pending && !item.rejection_reasons.length))?.id ?? null;
  }
  const hasRejected = candidates.some((item) => !item.available);
  const allUnreachable = candidates.length && candidates.every((item) => item.wrist_reachable === false);
  const options = Object.entries(graspFilterLabels).map(([key, label]) =>
    '<option value="' + key + '"' + (key === graspFilter ? ' selected' : '') + '>'
    + label + ' (' + groups[key].length + ')</option>').join("");
  const emptyMessage = !groups.all.length ? "No 3D candidates reached review. See the diagnostics below."
    : graspFilter === "generator" ? "No candidates passed the grasp generator. Choose All grasps to review rejected candidates."
    : "No candidates passed all checks.";
  const profile = episode.grasp_profiles?.[episode.grasp_profile];
  return '<p class="muted">Plan approach · ' + escapeHtml(step.direction)
    + (profile ? ' · Previewing ' + escapeHtml(profileLabel(episode.grasp_profile)) + ' profile'
      : episode.fallback ? ' · Top fallback' : '')
    + '. Drag to orbit.</p>'
    + (episode.grasp_z_offset_mm ? '<p class="muted">Grasp height offset · +'
      + escapeHtml(episode.grasp_z_offset_mm) + ' mm along robot Z</p>' : '')
    + '<label class="grasp-filter">Grasps<select id="grasp-filter">' + options + '</select></label>'
    + '<canvas id="view3d" aria-label="Target cloud and candidate grasps"></canvas>'
    + surroundingPointsControl()
    + (hasRejected ? '<label class="check"><input type="checkbox" id="show-rejected-grasps" checked> Show rejected grasps (amber)</label>' : '')
    + (!candidates.length ? '<p class="muted">' + emptyMessage + '</p>' : '')
    + (allUnreachable && graspFilter === "generator" ? '<p class="muted">These candidates exceed the wrist limits. Choose All grasps to see more candidates.</p>' : '')
    + '<div class="candidates">' + candidates.map((item) => {
      const checks = item.rejection_reasons?.length ? "Rejected · " + graspRejections(item)
        : "Width " + (1000 * item.width_m).toFixed(1) + " mm";
      const wrist = item.wrist_reachable === false ? " · Wrist orientation unreachable"
        : item.wrist_requires_finger_swap ? " · Wrist orientation reachable with fingers swapped"
        : item.wrist_reachable === true ? " · Wrist orientation reachable" : "";
      return '<label class="candidate"><input name="grasp" type="radio" value="' + escapeHtml(item.id)
        + '"' + (item.id === selected ? " checked" : "")
        + '><span>' + escapeHtml(item.id) + "<small>" + (profile ? "Profile pose" : item.direction_error_deg.toFixed(1) + "°")
        + wrist + "</small><small>" + escapeHtml(checks) + "</small>"
        + (item.clearance_pending ? "<small>Clearance will be checked when planning.</small>" : "")
        + "</span></label>";
    }).join("") + '</div>' + graspProfiles() + '<p id="grasp-planning-status" class="notice error" role="status" hidden></p>'
    + '<p id="selected-grasp-reasons" class="notice" hidden></p>'
    + '<label class="check" id="grasp-override-label" hidden><input type="checkbox" id="grasp-override"> I reviewed the rejection and want to plan this grasp.</label>'
    + '<div class="controls"><button id="plan-grasp" data-command="select_grasp" disabled hidden>Plan approach</button>'
    + (!profile && step.direction !== "top" ? button(episode.fallback ? "Return to requested side" : "Review top fallback", "choose_direction", "secondary") : "")
    + button("Regenerate grasps", "regenerate_grasps", "secondary") + button("Return to masks", "edit_masks", "secondary")
    + button("Repeat capture", "recapture_scene", "secondary")
    + '</div><details><summary>Grasp diagnostics by view</summary><pre>'
    + escapeHtml(JSON.stringify(episode.grasp_diagnostics, null, 2)) + "</pre></details>";
}

function updateGraspSelection() {
  const plan = $("plan-grasp");
  if (!plan) return;
  const candidate = episode.candidates.find((item) => item.id === selected);
  const rejected = candidate?.rejection_reasons?.length > 0;
  const unreachable = candidate?.wrist_reachable === false;
  $("grasp-planning-status").hidden = !unreachable;
  $("grasp-planning-status").textContent = unreachable
    ? "Planning blocked. The wrist cannot reach this orientation within its calibrated tilt and shaft limits." : "";
  const warning = $("selected-grasp-reasons");
  warning.hidden = !rejected;
  warning.textContent = rejected ? "Overridable grasp checks · " + graspRejections(candidate) : "";
  $("grasp-override-label").hidden = !rejected || unreachable;
  plan.hidden = !candidate;
  plan.disabled = !candidate || unreachable || (rejected && !$("grasp-override").checked);
  plan.textContent = rejected ? "Override rejection and plan approach" : "Approve selection and plan approach";
}

function handFrame(sample, fingerLength) {
  const metres = (position) => position.map(value => value / 1000);
  const tips = sample.tip_positions_mm.map(metres);
  return {
    tcp: metres(sample.tcp_mm),
    pivot: metres(sample.pivot_mm),
    tips,
    palm: tips.map(tip => tip.map((value, i) => value - fingerLength * sample.approach[i])),
  };
}

function renderCanvas() {
  const canvas = $("view3d");
  if (!canvas) return;
  const cloud = episode.cloud?.points || [];
  const nearby = episode.cloud?.context || [];
  const paths = episode.adjustment_draft?.path || episode.path || [];
  const waypoints = paths.map((sample) => sample.tcp_mm.map((n) => n / 1000));
  const frames = paths.map(sample => handFrame(sample, episode.delta_model.geometry.fingers_length_mm / 1000));
  const slider = $("motion-time");
  const playButton = $("motion-play");
  let frameIndex = 0;
  let frameBlend = 0;
  const displayed = episode.stage === "review_grasps" ? graspGroups()[graspFilter] : [];
  const graspSegments = (candidate) => candidate.preview_segments_m || candidate.segments_m;
  const showContext = $("show-scene-context");
  const showRejected = $("show-rejected-grasps");
  let visibleNearby, visibleGrasps, center, diameter;
  const fit = () => {
    visibleNearby = !showContext || showContext.checked ? nearby : [];
    visibleGrasps = displayed.filter((candidate) => candidate.available || candidate.id === selected || showRejected?.checked);
    const extent = [...cloud, ...visibleNearby, ...waypoints,
      ...frames.flatMap(frame => [frame.pivot, ...frame.palm, ...frame.tips])];
    for (const candidate of visibleGrasps) {
      for (const [p, q] of graspSegments(candidate)) extent.push(p, q);
    }
    if (!extent.length) return;
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const point of extent) for (let i = 0; i < 3; i++) {
      lo[i] = Math.min(lo[i], point[i]); hi[i] = Math.max(hi[i], point[i]);
    }
    center = lo.map((n, i) => (n + hi[i]) / 2);
    diameter = Math.max(0.04, Math.hypot(...hi.map((n, i) => n - lo[i])));
  };
  const context = canvas.getContext("2d");
  const reviewingGrasps = episode.stage === "review_grasps";
  let {azimuth, elevation, zoom} = (reviewingGrasps && graspOrbit) || {azimuth: -.44, elevation: .60, zoom: 1};
  let drag;
  const draw = () => {
    if (canvas.width !== canvas.clientWidth) canvas.width = canvas.clientWidth;
    if (canvas.height !== canvas.clientHeight) canvas.height = canvas.clientHeight;
    if (!center) return;
    const scale = Math.min(canvas.width, canvas.height) * 0.9 * zoom / diameter;
    const ca = Math.cos(azimuth), sa = Math.sin(azimuth);
    const ce = Math.cos(elevation), se = Math.sin(elevation);
    const project = (point) => {
      const [x, y, z] = point.map((n, i) => n - center[i]);
      const depth = sa * x + ca * y;
      return [canvas.width / 2 + scale * (ca * x - sa * y), canvas.height / 2 - scale * (ce * z - se * depth)];
    };
    const line = (p, q, color, width, dashed = false) => {
      context.strokeStyle = color; context.lineWidth = width;
      context.setLineDash(dashed ? [5, 4] : []);
      context.beginPath(); context.moveTo(...project(p)); context.lineTo(...project(q)); context.stroke();
    };
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.fillStyle = "#758988";
    for (const point of visibleNearby) context.fillRect(...project(point), 1.2, 1.2);
    for (const row of cloud) {
      context.fillStyle = "rgb(" + row.slice(3).join(",") + ")";
      context.fillRect(...project(row.slice(0, 3)), 2, 2);
    }
    for (const candidate of visibleGrasps) {
      if (candidate.id === selected) continue;
      for (const [p, q] of graspSegments(candidate)) {
        line(p, q, candidate.available ? "#a1acac" : "#ffc36b", candidate.available ? 1 : 2, !candidate.available);
      }
    }
    const chosen = displayed.find((candidate) => candidate.id === selected);
    if (chosen) for (const [p, q] of graspSegments(chosen)) line(p, q, "#78f2ac", 3);
    for (let i = 1; i < waypoints.length; i++) line(waypoints[i - 1], waypoints[i], "#ffc36b", 3);
    if (frames.length) {
      const current = frames[frameIndex];
      const next = frames[frameIndex + 1] || current;
      const blend = (a, b) => a.map((value, i) => value + (b[i] - value) * frameBlend);
      const palm = current.palm.map((point, i) => blend(point, next.palm[i]));
      const palmCenter = palm[0].map((value, i) => (value + palm[1][i]) / 2);
      line(blend(current.pivot, next.pivot), palmCenter, "#a4f2e6", 2);
      line(...palm, "#a4f2e6", 3);
      line(palm[0], blend(current.tips[0], next.tips[0]), "#63caff", 4);
      line(palm[1], blend(current.tips[1], next.tips[1]), "#78f2ac", 4);
      const [x, y] = project(blend(current.tcp, next.tcp));
      context.fillStyle = "#fff";
      context.beginPath(); context.arc(x, y, 3, 0, 2 * Math.PI); context.fill();
    }
  };
  canvas.onpointerdown = (event) => {
    drag = [event.clientX, event.clientY]; canvas.setPointerCapture(event.pointerId);
  };
  canvas.onpointermove = (event) => {
    if (!drag) return;
    azimuth += (event.clientX - drag[0]) / 180;
    elevation = Math.max(-1.4, Math.min(1.4, elevation + (event.clientY - drag[1]) / 180));
    if (reviewingGrasps) graspOrbit = {azimuth, elevation, zoom};
    drag = [event.clientX, event.clientY]; draw();
  };
  canvas.onpointerup = canvas.onpointercancel = () => { drag = null; };
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    zoom = Math.max(.4, Math.min(6, zoom * Math.exp(-event.deltaY / 500)));
    if (reviewingGrasps) graspOrbit = {azimuth, elevation, zoom};
    draw();
  }, {passive: false});
  const refit = () => { fit(); draw(); };
  canvas.redraw = refit;
  showContext?.addEventListener("change", refit);
  showRejected?.addEventListener("change", refit);
  fit();
  if (slider) {
    const duration = paths.at(-1).time_s;
    let time = 0;
    let running = false;
    let previous;
    let animation;
    const seek = (seconds) => {
      time = seconds;
      const upper = paths.findIndex(sample => sample.time_s > time);
      frameIndex = upper < 0 ? paths.length - 1 : Math.max(0, upper - 1);
      const start = paths[frameIndex].time_s;
      const end = paths[frameIndex + 1]?.time_s ?? start;
      frameBlend = end > start ? (time - start) / (end - start) : 0;
      slider.value = String(time);
      $("motion-clock").textContent = time.toFixed(1) + " / " + duration.toFixed(1) + " s";
      const label = paths[frameIndex].segment_label;
      if (label) {
        $("motion-segment").hidden = false;
        $("motion-segment").textContent = label;
      }
      draw();
    };
    const pause = () => {
      cancelAnimationFrame(animation);
      running = false;
      playButton.textContent = time >= duration ? "Replay" : "Play";
    };
    const tick = (now) => {
      if (!canvas.isConnected) return;
      const elapsed = previous === undefined ? 0 : now - previous;
      previous = now;
      seek(Math.min(duration, time + elapsed / 1000 * Math.max(1, duration / 7)));
      if (time < duration) animation = requestAnimationFrame(tick);
      else pause();
    };
    const play = () => {
      if (time >= duration) seek(0);
      previous = undefined;
      running = true;
      playButton.textContent = "Pause";
      animation = requestAnimationFrame(tick);
    };
    playButton.addEventListener("click", () => running ? pause() : play());
    slider.addEventListener("input", () => { seek(slider.valueAsNumber); pause(); });
    seek(0);
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) play();
  } else {
    draw();
  }
}

document.addEventListener("change", (event) => {
  if (event.target.name === "grasp") {
    selected = event.target.value;
    $("grasp-override").checked = false;
    const message = $("episode-message");
    if (message) message.hidden = true;
    updateGraspSelection();
    $("view3d")?.redraw();
  } else if (event.target.id === "grasp-override") {
    updateGraspSelection();
  } else if (event.target.name === "grasp-profile" && !locked) {
    const profile = event.target.value;
    $("grasp-profiles").disabled = true;
    $("plan-grasp").disabled = true;
    $("grasp-profile-status").textContent = profile === "none"
      ? "Restoring generated orientations…" : "Checking " + profileLabel(profile) + " profile clearance…";
    request("choose_grasp_profile", {profile});
  } else if (event.target.id === "grasp-filter") {
    graspFilter = event.target.value;
    render();
    $("grasp-filter")?.focus();
  }
});

$("review").addEventListener("click", (event) => {
  const command = event.target.closest("[data-command]")?.dataset.command;
  if (!command) return;
  const reviewFields = {
    abandon: "abandon-okay",
    retry_fingers: "finger-recovery-reviewed",
    skip_fingers: "finger-skip-reviewed",
    retry_motion: "motion-recovery-reviewed",
    skip_motion: "motion-skip-reviewed",
    retry_missing: "kinect-idle-reviewed",
  };
  request(command, {
    reviewed: $(reviewFields[command] || "reviewed")?.checked,
    candidate_id: selected,
    override_rejection: $("grasp-override")?.checked === true,
    fallback: !episode.fallback,
    camera_id: $("placement-camera")?.value,
    offset_mm: $("placement-offset")?.valueAsNumber,
    delta_mm: command === "jog" ? ["x", "y", "z"].map((axis) => Number($("jog-" + axis).value)) : null,
    delta_deg: command === "jog" ? ["tilt", "shaft", "upper"].map((axis) => Number($("jog-" + axis)?.value ?? 0)) : null,
  });
});
$("stop").onclick = () => {
  if (locked) stopQueued = true;
  else request("stop");
};
$("refresh-setup").onclick = () => loadSetup().catch(showError);
$("workspace").onchange = async () => {
  try {
    const id = $("workspace").value;
    fill("scene", id ? (await api("/api/setup?workspace=" + encodeURIComponent(id))).entries : [], "Choose a scene");
  } catch (error) { showError(error); }
};
$("start").onsubmit = async (event) => {
  event.preventDefault();
  if (locked) return;
  locked = true;
  try {
    showError(null);
    const plan = JSON.parse(await $("plan").files[0].text());
    episode = await api("/api/episode", {workspace: $("workspace").value, scene: $("scene").value,
      plan, confirmed: $("binding").checked});
    selected = null;
    render();
  } catch (error) { showError(error); }
  finally { locked = false; }
};

async function startup() {
  episode = await api("/api/episode");
  render();
  if (!episode || closed()) await loadSetup();
}
startup().catch(showError);
