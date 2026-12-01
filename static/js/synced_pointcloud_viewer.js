import * as THREE from "three";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";

const ROOT_SELECTOR = "[data-synced-pointcloud-viewer]";
const WORLD_UP = new THREE.Vector3(0, 0, 1);
const LOOK_SENSITIVITY = 0.0032;
const ORBIT_SENSITIVITY = 0.005;
const METHOD_PREDICTOR_NAV_SPEED_MULTIPLIER = 8.0;
let activeKeyboardPanel = null;
let activeViewerRoot = null;

function setActiveKeyboardPanel(panel) {
  if (activeKeyboardPanel === panel) {
    return;
  }
  activeKeyboardPanel?.clearNavigationState();
  activeKeyboardPanel = panel;
}

function clearActiveKeyboardPanel(panel) {
  if (activeKeyboardPanel === panel) {
    activeKeyboardPanel = null;
  }
}

function setActiveViewerRoot(root) {
  if (activeViewerRoot === root) {
    return;
  }
  if (activeViewerRoot?.syncedPointCloudPanel) {
    destroyRoot(activeViewerRoot);
  }
  activeViewerRoot = root;
}

class SyncedPointCloudPanel {
  constructor(root) {
    this.root = root;
    this.basePath = root.dataset.assetRoot || ".";
    this.manifestUrl = root.dataset.manifest;
    this.viewerNodes = Array.from(root.querySelectorAll("[data-pointcloud-panel]"));
    this.navButtons = Array.from(root.querySelectorAll("[data-nav-key]"));
    this.fastButtons = Array.from(root.querySelectorAll("[data-nav-fast]"));
    this.orbitButtons = Array.from(root.querySelectorAll("[data-nav-orbit]"));
    this.joystickPad = root.querySelector("[data-joystick-pad]");
    this.joystickHandle = root.querySelector("[data-joystick-handle]");
    this.verticalJoystickPad = root.querySelector("[data-vertical-joystick-pad]");
    this.verticalJoystickHandle = root.querySelector("[data-vertical-joystick-handle]");
    this.predToggle = root.querySelector("[data-toggle-pred]");
    this.gtToggle = root.querySelector("[data-toggle-gt]");
    this.gtControl = this.gtToggle?.closest(".interactive-control");
    this.gtOverlapToggle = root.querySelector("[data-toggle-gt-overlap]");
    this.gtOverlapControl = this.gtOverlapToggle?.closest(".interactive-control");
    this.lightBgToggle = root.querySelector("[data-toggle-light-bg]");
    this.resetButton = root.querySelector("[data-reset-camera]");
    this.statusNode = root.querySelector("[data-viewer-status]");
    this.loader = new PLYLoader();
    this.geometryCache = new Map();
    this.viewers = [];
    this.sharedCameraState = null;
    this.initialCameraState = null;
    this.loadedBounds = new THREE.Box3();
    this.worldUp = WORLD_UP.clone();
    this.navKeys = new Set();
    this.navFrame = null;
    this.lastNavTime = 0;
    this.navigationSpeed = 1.0;
    this.keyboardFastMove = false;
    this.screenFastMove = false;
    this.orbitMode = false;
    this.touchMove = new THREE.Vector3();
    this.joystickPointerId = null;
    this.verticalJoystickPointerId = null;
    this.pointerLook = null;
    this.pointerInside = false;
    this.inViewport = false;
    this.visibilityObserver = null;
    this.assetLoadObserver = null;
    this.startedAssetLoad = false;
    this.methodLoadPromise = null;
    this.gtLoadPromise = null;
    this.gtOverlapLoadPromise = null;
    this.assetGeneration = 0;
    this.destroyed = false;
    this.handleWindowKeyDown = (event) => this.handleKeyDown(event);
    this.handleWindowKeyUp = (event) => this.handleKeyUp(event);
    this.handleWindowBlur = () => this.clearNavigationState();
    this.handleWindowResize = () => this.resizeAll();
    this.handleRootPointerEnter = () => {
      this.pointerInside = true;
      this.activateKeyboard();
    };
    this.handleRootPointerLeave = () => {
      this.pointerInside = false;
      if (!this.root.contains(document.activeElement)) {
        clearActiveKeyboardPanel(this);
      }
      this.clearNavigationState();
    };
    this.handleRootFocusIn = () => this.activateKeyboard();
  }

  async init() {
    this.manifest = await this.loadManifest();
    if (this.destroyed) {
      return;
    }
    this.worldUp = parseCameraUp(this.manifest.camera?.up);
    this.populatePanelsFromManifest();
    this.viewerNodes = Array.from(this.root.querySelectorAll("[data-pointcloud-panel]"));
    const sceneName = this.root.querySelector("[data-scene-name]");
    if (sceneName) {
      sceneName.textContent = [
        this.manifest.dataset,
        this.manifest.sequence,
      ].filter(Boolean).join(" / ");
    }
    this.installErrorScale();
    this.root.tabIndex = 0;
    this.viewers = this.viewerNodes.map((node, index) => this.createViewer(node, index));
    this.resetButton?.addEventListener("click", () => this.resetCamera());
    this.predToggle?.addEventListener("change", () => this.setPredVisible(Boolean(this.predToggle.checked)));
    if (this.manifest.overlays?.gtRgbPly) {
      this.gtToggle?.addEventListener("change", () => this.setGtVisible(Boolean(this.gtToggle.checked)));
    } else if (this.gtControl) {
      this.gtControl.hidden = true;
    }
    if (this.manifest.overlays?.gtOverlapPly) {
      this.gtOverlapToggle?.addEventListener("change", () => this.setGtOverlapVisible(Boolean(this.gtOverlapToggle.checked)));
    } else if (this.gtOverlapControl) {
      this.gtOverlapControl.hidden = true;
    }
    this.lightBgToggle?.addEventListener("change", () => this.setLightBackground(Boolean(this.lightBgToggle.checked)));
    this.navButtons.forEach((button) => this.installNavButton(button));
    this.fastButtons.forEach((button) => this.installFastButton(button));
    this.orbitButtons.forEach((button) => this.installOrbitButton(button));
    this.installTouchControls();
    this.installKeyboardActivation();
    window.addEventListener("keydown", this.handleWindowKeyDown);
    window.addEventListener("keyup", this.handleWindowKeyUp);
    window.addEventListener("blur", this.handleWindowBlur);
    window.addEventListener("resize", this.handleWindowResize);

    this.renderAll();
    this.scheduleInitialAssetLoad();
  }

  async switchScene(manifestUrl, basePath, options = {}) {
    const generation = ++this.assetGeneration;
    this.clearNavigationState();
    this.basePath = basePath || ".";
    this.manifestUrl = manifestUrl;
    this.resetLoadedPointClouds();
    this.root.querySelectorAll("[data-error-scale]").forEach((node) => node.remove());
    this.setLoadingMessages("Loading 3D point clouds...");
    this.setStatus("Loading 3D point clouds...");

    const nextManifest = await this.loadManifest();
    if (this.destroyed || generation !== this.assetGeneration) {
      return;
    }
    if ((nextManifest.methods || []).length !== this.viewers.length) {
      throw new Error("Carousel scenes must keep the same number of viewer columns.");
    }

    this.manifest = nextManifest;
    this.worldUp = parseCameraUp(this.manifest.camera?.up);
    this.installErrorScale();
    this.syncViewersToManifest();
    this.updateSceneName();
    this.resetControlStateForScene();
    this.renderAll();

    if (options.loadImmediately) {
      this.requestAssetLoad();
    } else {
      this.clearLoadingMessages();
      this.setStatus("Click to load 3D point clouds.");
    }
  }

  updateSceneName() {
    const sceneName = this.root.querySelector("[data-scene-name]");
    if (!sceneName) {
      return;
    }
    sceneName.textContent = [
      this.manifest.dataset,
      this.manifest.sequence,
    ].filter(Boolean).join(" / ");
  }

  syncViewersToManifest() {
    for (const [index, viewer] of this.viewers.entries()) {
      const method = this.manifest.methods[index];
      if (!method) {
        continue;
      }
      viewer.method = method;
      viewer.camera.near = this.manifest.camera?.near || 0.001;
      viewer.camera.far = this.manifest.camera?.far || 1000;
      viewer.camera.up.copy(this.worldUp);
      viewer.camera.updateProjectionMatrix();
      viewer.node.classList.remove("is-missing");
      viewer.node.querySelector("[data-method-label]").textContent = method.label;
      const subtitle = viewer.node.querySelector("[data-method-subtitle]");
      if (subtitle) {
        subtitle.textContent = method.subtitle || "";
      }
      const score = viewer.node.querySelector("[data-method-score]");
      if (score) {
        score.textContent = formatScore(method.score);
        score.hidden = !method.score;
      }
    }
  }

  resetControlStateForScene() {
    if (this.predToggle) {
      this.predToggle.checked = true;
    }
    if (this.gtToggle) {
      this.gtToggle.checked = false;
      if (this.gtControl) {
        this.gtControl.hidden = !this.manifest.overlays?.gtRgbPly;
      }
    }
    if (this.gtOverlapToggle) {
      this.gtOverlapToggle.checked = false;
      if (this.gtOverlapControl) {
        this.gtOverlapControl.hidden = !this.manifest.overlays?.gtOverlapPly;
      }
    }
    if (this.lightBgToggle) {
      this.lightBgToggle.checked = false;
      this.setLightBackground(false);
    }
  }

  resetLoadedPointClouds() {
    this.loadedBounds.makeEmpty();
    this.sharedCameraState = null;
    this.initialCameraState = null;
    this.startedAssetLoad = false;
    this.methodLoadPromise = null;
    this.gtLoadPromise = null;
    this.gtOverlapLoadPromise = null;

    for (const viewer of this.viewers) {
      for (const key of ["methodPoints", "gtPoints", "gtOverlapPoints"]) {
        const points = viewer[key];
        if (!points) {
          continue;
        }
        viewer.scene.remove(points);
        points.material?.dispose();
        viewer[key] = null;
      }
      viewer.node.classList.remove("is-missing");
    }

    for (const promise of this.geometryCache.values()) {
      promise.then((geometry) => geometry.dispose()).catch(() => {});
    }
    this.geometryCache.clear();
  }

  populatePanelsFromManifest() {
    const grid = this.root.querySelector("[data-pointcloud-grid]");
    if (!grid || this.root.querySelector("[data-pointcloud-panel]")) {
      return;
    }
    const methods = Array.isArray(this.manifest?.methods) ? this.manifest.methods : [];
    for (const method of methods) {
      const panel = document.createElement("div");
      panel.className = "synced-viewer-panel";
      panel.dataset.pointcloudPanel = "";
      panel.innerHTML = `
        <div class="synced-viewer-label">
          <strong data-method-label>${method.label || ""}</strong>
          <span class="synced-viewer-subtitle" data-method-subtitle></span>
        </div>
        <div class="synced-viewer-score" data-method-score></div>
        <div class="synced-viewer-canvas" data-pointcloud-canvas></div>
        <div class="missing-message" data-missing-message></div>
      `;
      grid.appendChild(panel);
    }
  }

  installErrorScale() {
    const header = this.root.querySelector(".interactive-row-header");
    if (!header || header.querySelector("[data-error-scale]")) {
      return;
    }
    const unit = this.manifest.errorUnit || "cm";
    const maxValue = this.manifest.errorMax ?? (this.manifest.errorMaxCm ?? 10);
    const label = this.manifest.errorScaleTitle || "3D error";
    const labelsHtml = this.manifest.errorScaleLabels === false
      ? ""
      : `<span class="interactive-error-scale-labels"><span>0</span><span>${maxValue} ${unit}</span></span>`;
    const scale = document.createElement("div");
    scale.className = "interactive-error-scale";
    scale.dataset.errorScale = "";
    scale.innerHTML = `
      <span class="interactive-error-scale-title">${label}</span>
      <span class="interactive-error-scale-gradient" aria-hidden="true"></span>
      ${labelsHtml}
    `;
    const controls = header.querySelector(".interactive-controls");
    if (controls) {
      controls.prepend(scale);
    } else {
      header.appendChild(scale);
    }
  }

  installKeyboardActivation() {
    this.root.addEventListener("pointerenter", this.handleRootPointerEnter);
    this.root.addEventListener("pointerleave", this.handleRootPointerLeave);
    this.root.addEventListener("focusin", this.handleRootFocusIn);
    if ("IntersectionObserver" in window) {
      this.visibilityObserver = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          this.inViewport = Boolean(entry?.isIntersecting && entry.intersectionRatio > 0.25);
          if (!this.inViewport) {
            clearActiveKeyboardPanel(this);
            this.clearNavigationState();
          }
        },
        { threshold: [0, 0.25, 0.5] },
      );
      this.visibilityObserver.observe(this.root);
    } else {
      this.inViewport = true;
    }
  }

  scheduleInitialAssetLoad() {
    const start = () => {
      this.setLoadingMessages("Loading 3D point clouds...");
      this.setStatus("Loading 3D point clouds...");
      if ("requestIdleCallback" in window) {
        window.requestIdleCallback(() => this.requestAssetLoad(), { timeout: 1200 });
      } else {
        window.setTimeout(() => this.requestAssetLoad(), 600);
      }
    };
    const shouldWaitForViewport = this.root.dataset.loadWhenVisible !== "false" && "IntersectionObserver" in window;
    if (shouldWaitForViewport) {
      this.setLoadingMessages("Scroll here to load 3D point clouds...");
      this.setStatus("3D point clouds load when this viewer enters the viewport.");
      this.assetLoadObserver = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          if (!entry?.isIntersecting) {
            return;
          }
          this.assetLoadObserver?.disconnect();
          this.assetLoadObserver = null;
          start();
        },
        { rootMargin: "360px 0px", threshold: [0, 0.01] },
      );
      this.assetLoadObserver.observe(this.root);
      return;
    }
    if ("requestIdleCallback" in window) {
      window.requestIdleCallback(start, { timeout: 1200 });
    } else {
      window.setTimeout(start, 600);
    }
  }

  async loadManifest() {
    const response = await fetch(this.manifestUrl, { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`Failed to load manifest: ${this.manifestUrl}`);
    }
    return response.json();
  }

  createViewer(node, index) {
    const method = this.manifest.methods[index];
    if (!method) {
      throw new Error(`Missing method ${index} in ${this.manifestUrl}`);
    }

    node.querySelector("[data-method-label]").textContent = method.label;
    const subtitle = node.querySelector("[data-method-subtitle]");
    if (subtitle) {
      subtitle.textContent = method.subtitle || "";
    }
    let score = node.querySelector("[data-method-score]");
    if (!score) {
      score = document.createElement("div");
      score.className = "synced-viewer-score";
      score.dataset.methodScore = "";
      node.appendChild(score);
    }
    if (score) {
      score.textContent = formatScore(method.score);
      score.hidden = !method.score;
    }

    const canvasHost = node.querySelector("[data-pointcloud-canvas]");
    canvasHost.replaceChildren();
    const loadingNode = document.createElement("div");
    loadingNode.className = "loading-message";
    loadingNode.textContent = "Loading 3D point clouds...";
    node.appendChild(loadingNode);
    node.classList.add("is-loading");

    const scene = new THREE.Scene();
    scene.background = null;

    const camera = new THREE.PerspectiveCamera(45, 1, this.manifest.camera?.near || 0.001, this.manifest.camera?.far || 1000);
    camera.up.copy(this.worldUp);
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.domElement.tabIndex = 0;
    renderer.domElement.style.touchAction = "none";
    renderer.domElement.addEventListener("pointerdown", (event) => this.handlePointerDown(event));
    renderer.domElement.addEventListener("pointermove", (event) => this.handlePointerMove(event));
    renderer.domElement.addEventListener("pointerup", (event) => this.handlePointerUp(event));
    renderer.domElement.addEventListener("pointercancel", (event) => this.handlePointerUp(event));
    renderer.domElement.addEventListener("wheel", (event) => this.handleWheel(event), { passive: false });
    canvasHost.appendChild(renderer.domElement);

    scene.add(new THREE.AmbientLight(0xffffff, 1.0));
    const axes = new THREE.AxesHelper(0.25);
    axes.visible = false;
    scene.add(axes);

    const viewer = {
      node,
      method,
      canvasHost,
      scene,
      camera,
      renderer,
      target: new THREE.Vector3(),
      methodPoints: null,
      gtPoints: null,
      gtOverlapPoints: null,
      loadingNode,
    };
    if (this.lightBgToggle?.checked) {
      viewer.node.classList.add("is-light-bg");
    }
    this.resizeViewer(viewer);
    return viewer;
  }

  requestAssetLoad() {
    this.startAssetLoad();
  }

  startAssetLoad() {
    if (this.destroyed || this.startedAssetLoad) {
      return;
    }
    this.startedAssetLoad = true;
    const generation = this.assetGeneration;
    this.loadRequestedPointClouds(generation).catch((err) => {
      console.error(err);
      this.setStatus(err.message);
    });
  }

  async loadRequestedPointClouds(generation) {
    const tasks = [];
    if (!this.predToggle || this.predToggle.checked) {
      tasks.push(this.ensureMethodCloudsLoaded());
    }
    if (this.gtToggle?.checked) {
      tasks.push(this.ensureGtCloudsLoaded());
    }
    if (this.gtOverlapToggle?.checked) {
      tasks.push(this.ensureGtOverlapCloudsLoaded());
    }
    if (!tasks.length) {
      this.clearLoadingMessages();
      return;
    }
    await Promise.all(tasks);
    if (this.destroyed || generation !== this.assetGeneration) {
      return;
    }
    this.finishAssetLoad();
  }

  ensureMethodCloudsLoaded() {
    if (!this.methodLoadPromise) {
      this.setLoadingMessages("Loading predictions...");
      this.setStatus("Loading prediction point clouds...");
      this.methodLoadPromise = Promise.all(this.viewers.map((viewer) => this.loadMethodCloud(viewer)));
    }
    return this.methodLoadPromise;
  }

  ensureGtCloudsLoaded() {
    if (!this.manifest.overlays?.gtRgbPly) {
      return Promise.resolve();
    }
    if (!this.gtLoadPromise) {
      this.setLoadingMessages("Loading GT RGB overlay...");
      this.setStatus("Loading GT RGB overlay...");
      this.gtLoadPromise = Promise.all(this.viewers.map((viewer) => this.loadGtCloud(viewer)));
    }
    return this.gtLoadPromise;
  }

  ensureGtOverlapCloudsLoaded() {
    if (!this.manifest.overlays?.gtOverlapPly) {
      return Promise.resolve();
    }
    if (!this.gtOverlapLoadPromise) {
      this.setLoadingMessages("Loading GT overlap overlay...");
      this.setStatus("Loading GT overlap overlay...");
      this.gtOverlapLoadPromise = Promise.all(this.viewers.map((viewer) => this.loadGtOverlapCloud(viewer)));
    }
    return this.gtOverlapLoadPromise;
  }

  finishAssetLoad() {
    if (this.destroyed) {
      return;
    }
    if (!this.sharedCameraState && !this.loadedBounds.isEmpty()) {
      this.fitCameraToLoadedBounds();
    }
    this.setPredVisible(this.predToggle ? Boolean(this.predToggle.checked) : true, { loadIfNeeded: false });
    this.setGtVisible(Boolean(this.gtToggle?.checked), { loadIfNeeded: false });
    this.setGtOverlapVisible(Boolean(this.gtOverlapToggle?.checked), { loadIfNeeded: false });
    this.clearLoadingMessages();
    this.renderAll();
    this.setStatus("Drag to look. O = orbit. WASD/QE or joystick to move. Shift = nitro.");
  }

  async loadMethodCloud(viewer) {
    if (viewer.methodPoints) {
      return;
    }
    const generation = this.assetGeneration;
    const url = this.resolveAsset(viewer.method.errorPly);
    try {
      const geometry = await this.loadPlyGeometry(url);
      if (this.destroyed || generation !== this.assetGeneration) {
        return;
      }
      geometry.computeBoundingBox();
      if (geometry.boundingBox) {
        this.loadedBounds.union(geometry.boundingBox);
      }
      viewer.methodPoints = new THREE.Points(
        geometry,
        new THREE.PointsMaterial({
          size: this.manifest.pointSize || 2.2,
          color: this.isMethodPredictorScaffold(viewer) ? this.scaffoldColor() : 0xffffff,
          vertexColors: !this.isMethodPredictorScaffold(viewer),
          sizeAttenuation: false,
        }),
      );
      viewer.methodPoints.visible = this.predToggle ? Boolean(this.predToggle.checked) : true;
      viewer.scene.add(viewer.methodPoints);
      viewer.node.classList.remove("is-missing");
    } catch (err) {
      this.markMissing(viewer, `Missing prediction PLY: ${viewer.method.errorPly}`);
      console.warn(err);
    }
  }

  async loadGtCloud(viewer) {
    if (viewer.gtPoints) {
      return;
    }
    const generation = this.assetGeneration;
    const url = this.resolveAsset(this.manifest.overlays.gtRgbPly);
    try {
      const geometry = await this.loadPlyGeometry(url);
      if (this.destroyed || generation !== this.assetGeneration) {
        return;
      }
      geometry.computeBoundingBox();
      if (geometry.boundingBox) {
        this.loadedBounds.union(geometry.boundingBox);
      }
      viewer.gtPoints = new THREE.Points(
        geometry,
        new THREE.PointsMaterial({
          size: this.manifest.gtPointSize || 1.8,
          vertexColors: true,
          transparent: false,
          opacity: 1.0,
          depthTest: false,
          depthWrite: false,
          sizeAttenuation: false,
        }),
      );
      viewer.gtPoints.visible = Boolean(this.gtToggle?.checked);
      viewer.gtPoints.renderOrder = 10;
      viewer.scene.add(viewer.gtPoints);
    } catch (err) {
      this.setStatus(`GT overlay unavailable: ${this.manifest.overlays.gtRgbPly}`);
      console.warn(err);
    }
  }

  async loadGtOverlapCloud(viewer) {
    if (viewer.gtOverlapPoints) {
      return;
    }
    const generation = this.assetGeneration;
    const url = this.resolveAsset(this.manifest.overlays.gtOverlapPly);
    try {
      const geometry = await this.loadPlyGeometry(url);
      if (this.destroyed || generation !== this.assetGeneration) {
        return;
      }
      geometry.computeBoundingBox();
      if (geometry.boundingBox) {
        this.loadedBounds.union(geometry.boundingBox);
      }
      viewer.gtOverlapPoints = new THREE.Points(
        geometry,
        new THREE.PointsMaterial({
          size: this.manifest.gtOverlapPointSize || this.manifest.gtPointSize || 2.0,
          vertexColors: true,
          transparent: false,
          opacity: 1.0,
          depthTest: false,
          depthWrite: false,
          sizeAttenuation: false,
        }),
      );
      viewer.gtOverlapPoints.visible = Boolean(this.gtOverlapToggle?.checked);
      viewer.gtOverlapPoints.renderOrder = 11;
      viewer.scene.add(viewer.gtOverlapPoints);
    } catch (err) {
      this.setStatus(`GT overlap unavailable: ${this.manifest.overlays.gtOverlapPly}`);
      console.warn(err);
    }
  }

  loadPlyGeometry(url) {
    if (this.geometryCache.has(url)) {
      return this.geometryCache.get(url);
    }
    const promise = new Promise((resolve, reject) => {
      this.loader.load(
        url,
        (geometry) => {
          if (!geometry.getAttribute("color")) {
            reject(new Error(`PLY has no vertex colors: ${url}`));
            return;
          }
          geometry.computeBoundingSphere();
          resolve(geometry);
        },
        undefined,
        reject,
      );
    });
    this.geometryCache.set(url, promise);
    return promise;
  }

  fitCameraToLoadedBounds() {
    if (this.loadedBounds.isEmpty()) {
      this.resetCamera();
      return;
    }

    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    this.loadedBounds.getCenter(center);
    this.loadedBounds.getSize(size);
    const radius = Math.max(size.x, size.y, size.z) * 0.65 || 1.0;

    const manifestCamera = this.manifest.camera || {};
    const hasExplicitCamera = Array.isArray(manifestCamera.position) && Array.isArray(manifestCamera.target);
    const baseNavigationSpeed = Number.isFinite(Number(manifestCamera.navigationSpeed))
      ? Number(manifestCamera.navigationSpeed)
      : Math.max(radius * 0.9, 0.25);
    this.navigationSpeed = baseNavigationSpeed * this.navigationSpeedMultiplier();
    const target = hasExplicitCamera ? new THREE.Vector3(...manifestCamera.target) : center;
    const position = hasExplicitCamera
      ? new THREE.Vector3(...manifestCamera.position)
      : center.clone().add(new THREE.Vector3(0, -2.2 * radius, 0.8 * radius));

    this.initialCameraState = {
      position: position.clone(),
      target: target.clone(),
    };
    this.sharedCameraState = {
      position: position.clone(),
      target: target.clone(),
    };
    this.applySharedCameraState();
  }

  activateKeyboard() {
    setActiveKeyboardPanel(this);
  }

  handleKeyDown(event) {
    const tag = event.target?.tagName?.toLowerCase();
    const isViewerNavButton = tag === "button" && (
      event.target?.hasAttribute?.("data-nav-key")
      || event.target?.hasAttribute?.("data-nav-fast")
      || event.target?.hasAttribute?.("data-nav-orbit")
    );
    if (["input", "textarea", "select"].includes(tag) || (tag === "button" && !isViewerNavButton)) {
      return;
    }
    if (!this.keyboardActive()) {
      return;
    }
    const key = event.key.toLowerCase();
    if (key === "shift") {
      this.keyboardFastMove = true;
      return;
    }
    if (key === "o" && !event.altKey && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      if (event.repeat) {
        return;
      }
      this.setOrbitMode(!this.orbitMode);
      return;
    }
    if (!["w", "a", "s", "d", "q", "e"].includes(key) || event.altKey || event.ctrlKey || event.metaKey) {
      return;
    }
    if (event.shiftKey) {
      this.keyboardFastMove = true;
    }

    event.preventDefault();
    this.navKeys.add(key);
    this.startNavigationLoop();
  }

  installNavButton(button) {
    const key = String(button.dataset.navKey || "").toLowerCase();
    if (!["w", "a", "s", "d", "q", "e"].includes(key)) {
      return;
    }
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("contextmenu", (event) => event.preventDefault());
    button.addEventListener("selectstart", (event) => event.preventDefault());
    button.addEventListener("dragstart", (event) => event.preventDefault());
    button.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) {
        return;
      }
      event.preventDefault();
      this.activateKeyboard();
      this.root.focus({ preventScroll: true });
      button.setPointerCapture(event.pointerId);
      button.classList.add("is-active");
      button.setAttribute("aria-pressed", "true");
      this.navKeys.add(key);
      this.startNavigationLoop();
    });
    const stop = (event) => {
      if (button.hasPointerCapture(event.pointerId)) {
        button.releasePointerCapture(event.pointerId);
      }
      button.classList.remove("is-active");
      button.setAttribute("aria-pressed", "false");
      this.navKeys.delete(key);
    };
    button.addEventListener("pointerup", stop);
    button.addEventListener("pointercancel", stop);
  }

  installFastButton(button) {
    button.setAttribute("aria-pressed", this.screenFastMove ? "true" : "false");
    button.addEventListener("contextmenu", (event) => event.preventDefault());
    button.addEventListener("selectstart", (event) => event.preventDefault());
    button.addEventListener("dragstart", (event) => event.preventDefault());
    button.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) {
        return;
      }
      event.preventDefault();
      this.activateKeyboard();
      this.root.focus({ preventScroll: true });
    });
    button.addEventListener("click", (event) => {
      event.preventDefault();
      this.setScreenFastMove(!this.screenFastMove);
    });
  }

  installOrbitButton(button) {
    button.setAttribute("aria-pressed", this.orbitMode ? "true" : "false");
    button.addEventListener("contextmenu", (event) => event.preventDefault());
    button.addEventListener("selectstart", (event) => event.preventDefault());
    button.addEventListener("dragstart", (event) => event.preventDefault());
    button.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) {
        return;
      }
      event.preventDefault();
      this.activateKeyboard();
      this.root.focus({ preventScroll: true });
    });
    button.addEventListener("click", (event) => {
      event.preventDefault();
      this.setOrbitMode(!this.orbitMode);
    });
  }

  installTouchControls() {
    if (this.joystickPad && this.joystickHandle) {
      this.joystickPad.addEventListener("contextmenu", (event) => event.preventDefault());
      this.joystickPad.addEventListener("selectstart", (event) => event.preventDefault());
      this.joystickPad.addEventListener("dragstart", (event) => event.preventDefault());
      this.joystickPad.addEventListener("pointerdown", (event) => {
        if (event.button !== 0) {
          return;
        }
        event.preventDefault();
        this.activateKeyboard();
        this.root.focus({ preventScroll: true });
        this.joystickPointerId = event.pointerId;
        this.joystickPad.setPointerCapture(event.pointerId);
        this.updateJoystickMove(event);
      });
      this.joystickPad.addEventListener("pointermove", (event) => {
        if (event.pointerId !== this.joystickPointerId) {
          return;
        }
        event.preventDefault();
        this.updateJoystickMove(event);
      });
      const stopJoystick = (event) => {
        if (event.pointerId !== this.joystickPointerId) {
          return;
        }
        if (this.joystickPad.hasPointerCapture(event.pointerId)) {
          this.joystickPad.releasePointerCapture(event.pointerId);
        }
        this.joystickPointerId = null;
        this.resetJoystickMove();
      };
      this.joystickPad.addEventListener("pointerup", stopJoystick);
      this.joystickPad.addEventListener("pointercancel", stopJoystick);
    }

    if (this.verticalJoystickPad && this.verticalJoystickHandle) {
      this.verticalJoystickPad.addEventListener("contextmenu", (event) => event.preventDefault());
      this.verticalJoystickPad.addEventListener("selectstart", (event) => event.preventDefault());
      this.verticalJoystickPad.addEventListener("dragstart", (event) => event.preventDefault());
      this.verticalJoystickPad.addEventListener("pointerdown", (event) => {
        if (event.button !== 0) {
          return;
        }
        event.preventDefault();
        this.activateKeyboard();
        this.root.focus({ preventScroll: true });
        this.verticalJoystickPointerId = event.pointerId;
        this.verticalJoystickPad.setPointerCapture(event.pointerId);
        this.updateVerticalJoystickMove(event);
      });
      this.verticalJoystickPad.addEventListener("pointermove", (event) => {
        if (event.pointerId !== this.verticalJoystickPointerId) {
          return;
        }
        event.preventDefault();
        this.updateVerticalJoystickMove(event);
      });
      const stopVerticalJoystick = (event) => {
        if (event.pointerId !== this.verticalJoystickPointerId) {
          return;
        }
        if (this.verticalJoystickPad.hasPointerCapture(event.pointerId)) {
          this.verticalJoystickPad.releasePointerCapture(event.pointerId);
        }
        this.verticalJoystickPointerId = null;
        this.resetVerticalJoystickMove();
      };
      this.verticalJoystickPad.addEventListener("pointerup", stopVerticalJoystick);
      this.verticalJoystickPad.addEventListener("pointercancel", stopVerticalJoystick);
    }
  }

  updateJoystickMove(event) {
    const rect = this.joystickPad.getBoundingClientRect();
    const radius = Math.max(1, Math.min(rect.width, rect.height) * 0.34);
    const centerX = rect.left + rect.width / 2;
    const centerY = rect.top + rect.height / 2;
    const rawX = event.clientX - centerX;
    const rawY = event.clientY - centerY;
    const length = Math.hypot(rawX, rawY);
    const scale = length > radius ? radius / length : 1;
    const x = rawX * scale;
    const y = rawY * scale;
    const deadZone = 0.08;

    this.touchMove.x = Math.abs(x / radius) < deadZone ? 0 : x / radius;
    this.touchMove.y = Math.abs(y / radius) < deadZone ? 0 : -y / radius;
    this.joystickPad.classList.add("is-active");
    this.joystickHandle.style.transform = `translate(calc(-50% + ${x}px), calc(-50% + ${y}px))`;
    this.startNavigationLoop();
  }

  resetJoystickMove() {
    this.touchMove.x = 0;
    this.touchMove.y = 0;
    this.joystickPad?.classList.remove("is-active");
    if (this.joystickHandle) {
      this.joystickHandle.style.transform = "translate(-50%, -50%)";
    }
  }

  updateVerticalJoystickMove(event) {
    const rect = this.verticalJoystickPad.getBoundingClientRect();
    const radius = Math.max(1, rect.height * 0.34);
    const centerY = rect.top + rect.height / 2;
    const rawY = event.clientY - centerY;
    const y = Math.max(-radius, Math.min(radius, rawY));
    const normalized = -y / radius;
    const deadZone = 0.08;

    this.touchMove.z = Math.abs(normalized) < deadZone ? 0 : normalized;
    this.verticalJoystickPad.classList.add("is-active");
    this.verticalJoystickHandle.style.transform = `translate(-50%, calc(-50% + ${y}px))`;
    this.startNavigationLoop();
  }

  resetVerticalJoystickMove() {
    this.touchMove.z = 0;
    this.verticalJoystickPad?.classList.remove("is-active");
    if (this.verticalJoystickHandle) {
      this.verticalJoystickHandle.style.transform = "translate(-50%, -50%)";
    }
  }

  setScreenFastMove(active) {
    this.screenFastMove = Boolean(active);
    for (const button of this.fastButtons) {
      button.classList.toggle("is-active", this.screenFastMove);
      button.setAttribute("aria-pressed", this.screenFastMove ? "true" : "false");
    }
  }

  setOrbitMode(active) {
    this.orbitMode = Boolean(active);
    for (const button of this.orbitButtons) {
      button.classList.toggle("is-active", this.orbitMode);
      button.setAttribute("aria-pressed", this.orbitMode ? "true" : "false");
    }
    this.setStatus(this.orbitMode ? "Orbit mode: drag to orbit, scroll to zoom." : "Fly mode: drag to look, WASD/QE to move.");
  }

  fastMoveActive() {
    return this.keyboardFastMove || this.screenFastMove;
  }

  startNavigationLoop() {
    if (this.navFrame === null) {
      this.lastNavTime = performance.now();
      this.navFrame = requestAnimationFrame((time) => this.stepNavigation(time));
    }
  }

  clearNavigationState() {
    this.keyboardFastMove = false;
    this.navKeys.clear();
    this.touchMove.set(0, 0, 0);
    this.resetJoystickMove();
    this.resetVerticalJoystickMove();
    this.navButtons.forEach((button) => {
      button.classList.remove("is-active");
      button.setAttribute("aria-pressed", "false");
    });
  }

  handlePointerDown(event) {
    if (event.button !== 0) {
      return;
    }
    event.preventDefault();
    this.activateKeyboard();
    this.root.focus({ preventScroll: true });
    event.currentTarget.setPointerCapture(event.pointerId);
    this.pointerLook = {
      pointerId: event.pointerId,
      lastX: event.clientX,
      lastY: event.clientY,
    };
  }

  handlePointerMove(event) {
    if (!this.pointerLook || this.pointerLook.pointerId !== event.pointerId) {
      return;
    }
    event.preventDefault();
    const dx = event.clientX - this.pointerLook.lastX;
    const dy = event.clientY - this.pointerLook.lastY;
    this.pointerLook.lastX = event.clientX;
    this.pointerLook.lastY = event.clientY;
    if (this.orbitMode) {
      this.orbitAroundTarget(dx, dy);
    } else {
      this.lookInPlace(dx, dy);
    }
  }

  handlePointerUp(event) {
    if (!this.pointerLook || this.pointerLook.pointerId !== event.pointerId) {
      return;
    }
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    this.pointerLook = null;
  }

  handleWheel(event) {
    if (!this.sharedCameraState) {
      return;
    }
    event.preventDefault();
    if (this.orbitMode) {
      const direction = this.sharedCameraState.position.clone().sub(this.sharedCameraState.target);
      const distance = direction.length();
      if (distance > 1e-6) {
        const zoomUnits = THREE.MathUtils.clamp(event.deltaY / 120, -2.5, 2.5);
        const scale = Math.exp(zoomUnits * 0.12);
        direction.multiplyScalar(scale);
        this.sharedCameraState.position.copy(this.sharedCameraState.target).add(direction);
        this.applySharedCameraState();
        this.renderAll();
      }
      return;
    }
    const forward = this.currentForward();
    const wheelUnits = THREE.MathUtils.clamp(-event.deltaY / 120, -2.5, 2.5);
    const move = forward.multiplyScalar(wheelUnits * this.navigationSpeed * 0.38);
    this.sharedCameraState.position.add(move);
    this.sharedCameraState.target.add(move);
    this.applySharedCameraState();
    this.renderAll();
  }

  orbitAroundTarget(dx, dy) {
    if (!this.sharedCameraState) {
      return;
    }
    const target = this.sharedCameraState.target;
    const offset = this.sharedCameraState.position.clone().sub(target);
    const radius = offset.length();
    if (radius < 1e-6) {
      return;
    }

    const yaw = -dx * ORBIT_SENSITIVITY;
    const pitch = -dy * ORBIT_SENSITIVITY;
    offset.applyQuaternion(new THREE.Quaternion().setFromAxisAngle(this.worldUp, yaw));

    let forward = offset.clone().multiplyScalar(-1).normalize();
    let right = forward.clone().cross(this.worldUp);
    if (right.lengthSq() < 1e-12) {
      right = new THREE.Vector3(1, 0, 0);
    } else {
      right.normalize();
    }
    const pitchedOffset = offset.clone().applyQuaternion(new THREE.Quaternion().setFromAxisAngle(right, pitch));
    const pitchedForward = pitchedOffset.clone().multiplyScalar(-1).normalize();
    if (Math.abs(pitchedForward.dot(this.worldUp)) < 0.985) {
      offset.copy(pitchedOffset).setLength(radius);
    }

    this.sharedCameraState.position.copy(target).add(offset);
    this.applySharedCameraState();
    this.renderAll();
  }

  lookInPlace(dx, dy) {
    if (!this.sharedCameraState) {
      return;
    }
    const position = this.sharedCameraState.position;
    const lookDistance = Math.max(
      this.sharedCameraState.target.distanceTo(position),
      this.navigationSpeed * 0.5,
      1e-3,
    );
    const yaw = -dx * LOOK_SENSITIVITY;
    const pitch = -dy * LOOK_SENSITIVITY;
    const yawQuat = new THREE.Quaternion().setFromAxisAngle(this.worldUp, yaw);
    let forward = this.currentForward().applyQuaternion(yawQuat).normalize();

    let right = forward.clone().cross(this.worldUp);
    if (right.lengthSq() < 1e-12) {
      right = new THREE.Vector3(1, 0, 0);
    } else {
      right.normalize();
    }

    const pitchQuat = new THREE.Quaternion().setFromAxisAngle(right, pitch);
    const pitchedForward = forward.clone().applyQuaternion(pitchQuat).normalize();
    if (Math.abs(pitchedForward.dot(this.worldUp)) < 0.985) {
      forward = pitchedForward;
    }

    this.sharedCameraState.target.copy(position).add(forward.multiplyScalar(lookDistance));
    this.applySharedCameraState();
    this.renderAll();
  }

  currentForward() {
    const forward = this.sharedCameraState.target.clone().sub(this.sharedCameraState.position);
    if (forward.lengthSq() < 1e-12) {
      forward.set(0, 1, 0);
    }
    return forward.normalize();
  }

  handleKeyUp(event) {
    if (!this.keyboardActive() && event.key.toLowerCase() !== "shift") {
      return;
    }
    const key = event.key.toLowerCase();
    if (key === "shift") {
      this.keyboardFastMove = false;
      return;
    }
    if (!["w", "a", "s", "d", "q", "e"].includes(key)) {
      return;
    }
    this.navKeys.delete(key);
  }

  keyboardActive() {
    return activeKeyboardPanel === this && (this.pointerInside || this.root.contains(document.activeElement));
  }

  stepNavigation(time) {
    this.navFrame = null;
    if (!this.sharedCameraState || (this.navKeys.size === 0 && this.touchMove.lengthSq() === 0)) {
      return;
    }

    const dt = Math.min(0.05, Math.max(0.001, (time - this.lastNavTime) / 1000));
    this.lastNavTime = time;
    const forward = this.currentForward();

    let right = forward.clone().cross(this.worldUp);
    if (right.lengthSq() < 1e-12) {
      right = new THREE.Vector3(1, 0, 0);
    } else {
      right.normalize();
    }

    const move = new THREE.Vector3();
    if (this.navKeys.has("w")) move.add(forward);
    if (this.navKeys.has("s")) move.sub(forward);
    if (this.navKeys.has("d")) move.add(right);
    if (this.navKeys.has("a")) move.sub(right);
    if (this.navKeys.has("e")) move.add(this.worldUp);
    if (this.navKeys.has("q")) move.sub(this.worldUp);
    move.addScaledVector(right, this.touchMove.x);
    move.addScaledVector(forward, this.touchMove.y);
    move.addScaledVector(this.worldUp, this.touchMove.z);

    if (move.lengthSq() > 0) {
      const speed = this.navigationSpeed * (this.fastMoveActive() ? 3.0 : 1.0);
      const analogAmount = Math.min(1.0, move.length());
      move.normalize().multiplyScalar(speed * dt * analogAmount);
      this.sharedCameraState.position.add(move);
      this.sharedCameraState.target.add(move);
      this.applySharedCameraState();
      this.renderAll();
    }

    this.navFrame = requestAnimationFrame((nextTime) => this.stepNavigation(nextTime));
  }

  resetCamera() {
    const manifestCamera = this.manifest?.camera || {};
    const hasExplicitCamera = Array.isArray(manifestCamera.position) && Array.isArray(manifestCamera.target);
    const state = hasExplicitCamera
      ? {
          position: new THREE.Vector3(...manifestCamera.position),
          target: new THREE.Vector3(...manifestCamera.target),
        }
      : this.initialCameraState;
    if (!state) {
      return;
    }
    this.sharedCameraState = {
      position: state.position.clone(),
      target: state.target.clone(),
    };
    this.applySharedCameraState();
    this.renderAll();
  }

  applySharedCameraState() {
    if (!this.sharedCameraState) {
      return;
    }
    for (const viewer of this.viewers) {
      viewer.camera.position.copy(this.sharedCameraState.position);
      viewer.camera.up.copy(this.worldUp);
      viewer.target.copy(this.sharedCameraState.target);
      viewer.camera.lookAt(viewer.target);
      viewer.camera.updateMatrixWorld();
    }
  }

  setGtVisible(visible, options = {}) {
    const loadIfNeeded = options.loadIfNeeded !== false;
    if (visible && loadIfNeeded) {
      this.requestAssetLoad();
      this.ensureGtCloudsLoaded()
        .then(() => this.finishAssetLoad())
        .catch((err) => {
          console.error(err);
          this.setStatus(err.message);
        });
    }
    for (const viewer of this.viewers) {
      if (viewer.gtPoints) {
        viewer.gtPoints.visible = visible;
      }
    }
    this.renderAll();
  }

  setPredVisible(visible, options = {}) {
    const loadIfNeeded = options.loadIfNeeded !== false;
    if (visible && loadIfNeeded) {
      this.requestAssetLoad();
      this.ensureMethodCloudsLoaded()
        .then(() => this.finishAssetLoad())
        .catch((err) => {
          console.error(err);
          this.setStatus(err.message);
        });
    }
    for (const viewer of this.viewers) {
      if (viewer.methodPoints) {
        viewer.methodPoints.visible = visible;
      }
    }
    this.renderAll();
  }

  setGtOverlapVisible(visible, options = {}) {
    const loadIfNeeded = options.loadIfNeeded !== false;
    if (visible && loadIfNeeded) {
      this.requestAssetLoad();
      this.ensureGtOverlapCloudsLoaded()
        .then(() => this.finishAssetLoad())
        .catch((err) => {
          console.error(err);
          this.setStatus(err.message);
        });
    }
    for (const viewer of this.viewers) {
      if (viewer.gtOverlapPoints) {
        viewer.gtOverlapPoints.visible = visible;
      }
    }
    this.renderAll();
  }

  setLightBackground(enabled) {
    for (const viewer of this.viewers) {
      viewer.node.classList.toggle("is-light-bg", enabled);
    }
    this.updateScaffoldMaterialColors();
    this.renderAll();
  }

  resizeAll() {
    for (const viewer of this.viewers) {
      this.resizeViewer(viewer);
    }
    this.renderAll();
  }

  resizeViewer(viewer) {
    const rect = viewer.canvasHost.getBoundingClientRect();
    const width = Math.max(1, Math.floor(rect.width));
    const height = Math.max(1, Math.floor(rect.height));
    viewer.camera.aspect = width / height;
    viewer.camera.updateProjectionMatrix();
    viewer.renderer.setSize(width, height, false);
  }

  renderAll() {
    if (this.destroyed) {
      return;
    }
    for (const viewer of this.viewers) {
      viewer.renderer.render(viewer.scene, viewer.camera);
    }
  }

  resolveAsset(path) {
    if (/^https?:\/\//.test(path)) {
      return path;
    }
    return `${this.basePath.replace(/\/$/, "")}/${path.replace(/^\//, "")}`;
  }

  isMethodPredictorScaffold(viewer) {
    return this.root.classList.contains("method-predictor-card") && viewer.method?.id === "sfm_scaffold";
  }

  scaffoldColor() {
    return this.lightBgToggle?.checked ? 0x263238 : 0xecf0e6;
  }

  updateScaffoldMaterialColors() {
    const color = this.scaffoldColor();
    for (const viewer of this.viewers) {
      if (!this.isMethodPredictorScaffold(viewer) || !viewer.methodPoints?.material) {
        continue;
      }
      viewer.methodPoints.material.color.setHex(color);
      viewer.methodPoints.material.needsUpdate = true;
    }
  }

  navigationSpeedMultiplier() {
    return this.root.classList.contains("method-predictor-card")
      ? METHOD_PREDICTOR_NAV_SPEED_MULTIPLIER
      : 1.0;
  }

  markMissing(viewer, message) {
    viewer.node.classList.add("is-missing");
    const missing = viewer.node.querySelector("[data-missing-message]");
    if (missing) {
      missing.textContent = message;
    }
    this.setStatus("Some point-cloud assets are not present yet.");
  }

  setLoadingMessages(message) {
    for (const viewer of this.viewers) {
      if (viewer.methodPoints || viewer.gtPoints || viewer.gtOverlapPoints) {
        continue;
      }
      viewer.node.classList.add("is-loading");
      if (viewer.loadingNode) {
        viewer.loadingNode.textContent = message;
      }
    }
  }

  clearLoadingMessages() {
    for (const viewer of this.viewers) {
      viewer.node.classList.remove("is-loading");
    }
  }

  setStatus(message) {
    if (this.statusNode) {
      this.statusNode.textContent = message;
    }
  }

  destroy() {
    this.destroyed = true;
    this.visibilityObserver?.disconnect();
    this.assetLoadObserver?.disconnect();
    window.removeEventListener("keydown", this.handleWindowKeyDown);
    window.removeEventListener("keyup", this.handleWindowKeyUp);
    window.removeEventListener("blur", this.handleWindowBlur);
    window.removeEventListener("resize", this.handleWindowResize);
    this.root.removeEventListener("pointerenter", this.handleRootPointerEnter);
    this.root.removeEventListener("pointerleave", this.handleRootPointerLeave);
    this.root.removeEventListener("focusin", this.handleRootFocusIn);
    clearActiveKeyboardPanel(this);
    if (this.navFrame !== null) {
      cancelAnimationFrame(this.navFrame);
      this.navFrame = null;
    }
    for (const viewer of this.viewers) {
      for (const points of [viewer.methodPoints, viewer.gtPoints, viewer.gtOverlapPoints]) {
        if (points?.material) {
          points.material.dispose();
        }
      }
      viewer.renderer?.dispose();
      try {
        const gl = viewer.renderer?.getContext?.();
        if (gl && !gl.isContextLost?.()) {
          viewer.renderer?.forceContextLoss?.();
        }
      } catch (_err) {
        // Safari may already have evicted the context when the page exceeds its cap.
      }
      viewer.renderer?.domElement?.remove();
      viewer.loadingNode?.remove();
      viewer.node.classList.remove("is-loading");
    }
    for (const promise of this.geometryCache.values()) {
      promise.then((geometry) => geometry.dispose()).catch(() => {});
    }
    this.geometryCache.clear();
    this.viewers = [];
    this.sharedCameraState = null;
    this.initialCameraState = null;
    this.loadedBounds.makeEmpty();
    this.startedAssetLoad = false;
    this.methodLoadPromise = null;
    this.gtLoadPromise = null;
    this.gtOverlapLoadPromise = null;
    this.setStatus("Unloaded to keep the page lightweight.");
  }
}

const viewerRoots = Array.from(document.querySelectorAll(ROOT_SELECTOR));

function parseCameraUp(value) {
  if (!Array.isArray(value) || value.length !== 3) {
    return WORLD_UP.clone();
  }
  const up = new THREE.Vector3(Number(value[0]), Number(value[1]), Number(value[2]));
  if (!Number.isFinite(up.lengthSq()) || up.lengthSq() < 1e-12) {
    return WORLD_UP.clone();
  }
  return up.normalize();
}

function formatScore(score) {
  if (!score) {
    return "";
  }
  const match = String(score).match(/auc@10(?:cm|mm)?=([0-9.]+)/i);
  if (match) {
    return `AUC ${match[1]}`;
  }
  return String(score);
}

function initRoot(root, options = {}) {
  if (root.syncedPointCloudPanel) {
    return;
  }
  clearViewerWaitingForLoad(root);
  const replacesActiveViewer = Boolean(activeViewerRoot && activeViewerRoot !== root && activeViewerRoot.syncedPointCloudPanel);
  setActiveViewerRoot(root);
  if (replacesActiveViewer && !options.afterContextRelease) {
    window.setTimeout(() => {
      if (activeViewerRoot === root && !root.syncedPointCloudPanel) {
        initRoot(root, { ...options, afterContextRelease: true });
      }
    }, 120);
    return;
  }
  if (options.loadImmediately) {
    root.dataset.loadWhenVisible = "false";
  }
  const panel = new SyncedPointCloudPanel(root);
  root.syncedPointCloudPanel = panel;
  panel.init().catch((err) => {
    console.error(err);
    const status = root.querySelector("[data-viewer-status]");
    if (status) {
      status.textContent = err.message;
    }
  });
}

function usesViewerPreview(root) {
  return root.classList.contains("teaser-interactive") || root.classList.contains("qualitative-interactive-card");
}

function setViewerWaitingForLoad(root, message = "Click the preview to load 3D point clouds.") {
  root.classList.add("is-waiting-for-load");
  root.tabIndex = 0;
  const preview = root.querySelector("[data-viewer-preview]");
  if (preview) {
    preview.setAttribute("aria-hidden", "false");
  }
  const status = root.querySelector("[data-viewer-status]");
  if (status) {
    status.textContent = message;
  }
}

function clearViewerWaitingForLoad(root) {
  root.classList.remove("is-waiting-for-load");
  const preview = root.querySelector("[data-viewer-preview]");
  if (preview) {
    preview.setAttribute("aria-hidden", "true");
  }
}

function destroyRoot(root) {
  if (activeViewerRoot === root) {
    activeViewerRoot = null;
  }
  root.syncedPointCloudPanel?.destroy();
  root.syncedPointCloudPanel = null;
  root.querySelectorAll("[data-error-scale]").forEach((node) => node.remove());
  if (usesViewerPreview(root)) {
    root.querySelectorAll("[data-pointcloud-panel]").forEach((node) => node.remove());
    setViewerWaitingForLoad(root, "Viewer unloaded. Click the preview to load it again.");
  }
}

function resetPersistentViewerControls(root) {
  const selector = [
    "[data-toggle-pred]",
    "[data-toggle-gt]",
    "[data-toggle-gt-overlap]",
    "[data-toggle-light-bg]",
    "[data-reset-camera]",
    "[data-nav-key]",
    "[data-nav-fast]",
    "[data-joystick-pad]",
    "[data-vertical-joystick-pad]",
  ].join(",");
  for (const node of root.querySelectorAll(selector)) {
    const clone = node.cloneNode(true);
    if (clone.matches?.("[data-toggle-pred]")) {
      clone.checked = true;
      clone.setAttribute("checked", "");
    } else if (clone.matches?.("[data-toggle-gt], [data-toggle-gt-overlap], [data-toggle-light-bg]")) {
      clone.checked = false;
      clone.removeAttribute("checked");
    }
    if (
      clone.hasAttribute?.("data-nav-key") ||
      clone.hasAttribute?.("data-nav-fast")
    ) {
      clone.classList.remove("is-active");
      clone.setAttribute("aria-pressed", "false");
    }
    if (clone.hasAttribute?.("data-joystick-pad") || clone.hasAttribute?.("data-vertical-joystick-pad")) {
      clone.classList.remove("is-active");
      const handle = clone.querySelector("[data-joystick-handle], [data-vertical-joystick-handle]");
      if (handle) {
        handle.style.transform = "translate(-50%, -50%)";
      }
    }
    node.replaceWith(clone);
  }
}

function updateQualitativeCarouselHeader(root, option, index, total) {
  const title = root.querySelector("[data-carousel-title]");
  const subtitle = root.querySelector("[data-carousel-subtitle]");
  const tag = root.querySelector("[data-carousel-tag]");
  const counter = root.querySelector("[data-carousel-counter]");

  if (title) {
    title.textContent = option.dataset.title || option.textContent.trim();
  }
  if (subtitle) {
    subtitle.textContent = option.dataset.subtitle || "";
  }
  if (tag) {
    tag.textContent = option.dataset.tag || "";
    tag.className = `dataset-tag ${option.dataset.tagClass || ""}`.trim();
  }
  if (counter) {
    counter.textContent = `${index + 1} / ${total}`;
  }
}

function makeQualitativeCarouselOption(row, options = {}) {
  const option = document.createElement("option");
  option.dataset.title = row.title || row.dataset || "";
  option.dataset.tag = row.tag || "";
  option.dataset.tagClass = row.tagClass || "";
  option.dataset.subtitle = row.subtitle || "";
  option.dataset.manifest = row.manifest || "";
  option.dataset.assetRoot = row.assetRoot || "";
  option.dataset.dataset = row.dataset || "";
  option.dataset.sequence = row.sequence || "";
  option.textContent = options.sceneOnly
    ? (row.sequence || row.label || row.manifest || "scene")
    : (row.label || `${row.dataset || "scene"} / ${row.sequence || ""}`);
  return option;
}

function replaceSceneOptions(root, rows, currentManifest) {
  const select = root.querySelector("[data-carousel-select]");
  if (!select || !Array.isArray(rows) || rows.length === 0) {
    return;
  }
  const fragment = document.createDocumentFragment();
  const sceneOnly = Boolean(root.querySelector("[data-carousel-dataset-select]"));
  rows.forEach((row) => {
    fragment.appendChild(makeQualitativeCarouselOption(row, { sceneOnly }));
  });
  select.replaceChildren(fragment);
  const options = Array.from(select.options);
  const selectedIndex = Math.max(0, options.findIndex((option) => option.dataset.manifest === currentManifest));
  select.selectedIndex = selectedIndex;
  root.dataset.manifest = options[selectedIndex]?.dataset.manifest || root.dataset.manifest || "";
  root.dataset.assetRoot = options[selectedIndex]?.dataset.assetRoot || root.dataset.assetRoot || "";
  root.dataset.carouselDataset = options[selectedIndex]?.dataset.dataset || root.dataset.carouselDataset || "";
  root.dataset.initialSceneIndex = String(selectedIndex);
}

function datasetRowsForCarousel(root, datasetName) {
  const rows = Array.isArray(root.qualitativeCarouselRows) ? root.qualitativeCarouselRows : [];
  return rows.filter((row) => String(row.dataset || "") === String(datasetName || ""));
}

function populateDatasetSelect(root, rows, currentDataset) {
  const datasetSelect = root.querySelector("[data-carousel-dataset-select]");
  if (!datasetSelect) {
    return;
  }
  const datasets = [];
  const seen = new Set();
  rows.forEach((row) => {
    const datasetName = String(row.dataset || "");
    if (!datasetName || seen.has(datasetName)) {
      return;
    }
    seen.add(datasetName);
    datasets.push(datasetName);
  });
  const fragment = document.createDocumentFragment();
  datasets.forEach((datasetName) => {
    const datasetRows = rows.filter((row) => String(row.dataset || "") === datasetName);
    const first = datasetRows[0] || {};
    const option = document.createElement("option");
    option.value = datasetName;
    option.dataset.count = String(datasetRows.length);
    option.textContent = first.title || datasetName;
    fragment.appendChild(option);
  });
  datasetSelect.replaceChildren(fragment);
  const selectedIndex = Math.max(0, datasets.indexOf(String(currentDataset || "")));
  datasetSelect.selectedIndex = selectedIndex;
  root.dataset.carouselDataset = datasets[selectedIndex] || "";
}

function populateGroupedQualitativeCarouselOptions(root, rows) {
  const select = root.querySelector("[data-carousel-select]");
  const currentManifest = root.dataset.manifest || select?.selectedOptions?.[0]?.dataset.manifest || "";
  const matchingRow = rows.find((row) => row.manifest === currentManifest);
  const currentDataset = matchingRow?.dataset || root.dataset.carouselDataset || rows[0]?.dataset || "";
  root.qualitativeCarouselRows = rows;
  populateDatasetSelect(root, rows, currentDataset);
  const activeDataset = root.querySelector("[data-carousel-dataset-select]")?.value || currentDataset;
  replaceSceneOptions(root, datasetRowsForCarousel(root, activeDataset), currentManifest);
  root.qualitativeCarouselIndexLoaded = true;
}

function populateQualitativeCarouselOptions(root, rows) {
  const select = root.querySelector("[data-carousel-select]");
  if (!select || !Array.isArray(rows) || rows.length === 0) {
    return;
  }
  if (root.hasAttribute("data-carousel-group-by-dataset") || root.querySelector("[data-carousel-dataset-select]")) {
    populateGroupedQualitativeCarouselOptions(root, rows);
    return;
  }
  const currentManifest = root.dataset.manifest || select.selectedOptions?.[0]?.dataset.manifest || "";
  replaceSceneOptions(root, rows, currentManifest);
  root.qualitativeCarouselIndexLoaded = true;
}

function ensureQualitativeCarouselIndex(root) {
  const indexUrl = root.dataset.carouselIndex;
  if (!indexUrl || root.qualitativeCarouselIndexLoaded) {
    return Promise.resolve();
  }
  if (root.qualitativeCarouselIndexPromise) {
    return root.qualitativeCarouselIndexPromise;
  }
  const status = root.querySelector("[data-viewer-status]");
  if (status) {
    status.textContent = "Loading scene index...";
  }
  root.qualitativeCarouselIndexPromise = fetch(indexUrl)
    .then((response) => {
      if (!response.ok) {
        throw new Error(`Could not load qualitative scene index: ${response.status}`);
      }
      return response.json();
    })
    .then((rows) => {
      populateQualitativeCarouselOptions(root, rows);
      const select = root.querySelector("[data-carousel-select]");
      const options = Array.from(select?.options || []);
      if (options.length > 0) {
        updateQualitativeCarouselHeader(root, options[select.selectedIndex || 0], select.selectedIndex || 0, options.length);
      }
    })
    .catch((err) => {
      console.error(err);
      root.qualitativeCarouselIndexLoaded = true;
      if (status) {
        status.textContent = err.message;
      }
    });
  return root.qualitativeCarouselIndexPromise;
}

function switchQualitativeScene(root, index, sceneOptions = {}) {
  const select = root.querySelector("[data-carousel-select]");
  const options = Array.from(select?.options || []);
  if (!select || options.length === 0) {
    initRoot(root, { loadImmediately: Boolean(sceneOptions.loadImmediately) });
    return;
  }

  const wrappedIndex = ((index % options.length) + options.length) % options.length;
  const option = options[wrappedIndex];
  select.selectedIndex = wrappedIndex;
  root.dataset.manifest = option.dataset.manifest;
  root.dataset.assetRoot = option.dataset.assetRoot;
  updateQualitativeCarouselHeader(root, option, wrappedIndex, options.length);

  if (root.syncedPointCloudPanel) {
    root.syncedPointCloudPanel
      .switchScene(option.dataset.manifest, option.dataset.assetRoot, { loadImmediately: Boolean(sceneOptions.loadImmediately) })
      .catch((err) => {
        console.error(err);
        const status = root.querySelector("[data-viewer-status]");
        if (status) {
          status.textContent = err.message;
        }
      });
    return;
  }

  resetPersistentViewerControls(root);
  initRoot(root, { loadImmediately: Boolean(sceneOptions.loadImmediately) });
}

function installQualitativeCarousel(root, installOptions = {}) {
  if (root.dataset.carouselIndex && !root.qualitativeCarouselIndexLoaded) {
    ensureQualitativeCarouselIndex(root).then(() => installQualitativeCarousel(root, installOptions));
    return;
  }
  const select = root.querySelector("[data-carousel-select]");
  const sceneOptions = Array.from(select?.options || []);
  if (!select || sceneOptions.length === 0) {
    initRoot(root, { loadImmediately: true });
    return;
  }

  const currentIndex = () => Math.max(0, select.selectedIndex);
  if (!root.qualitativeCarouselInstalled) {
    root.querySelector("[data-carousel-prev]")?.addEventListener("click", () => {
      switchQualitativeScene(root, currentIndex() - 1, { loadImmediately: true });
    });
    root.querySelector("[data-carousel-next]")?.addEventListener("click", () => {
      switchQualitativeScene(root, currentIndex() + 1, { loadImmediately: true });
    });
    select.addEventListener("change", () => {
      switchQualitativeScene(root, currentIndex(), { loadImmediately: true });
    });
    const datasetSelect = root.querySelector("[data-carousel-dataset-select]");
    datasetSelect?.addEventListener("change", () => {
      root.dataset.carouselDataset = datasetSelect.value || "";
      replaceSceneOptions(root, datasetRowsForCarousel(root, datasetSelect.value), "");
      switchQualitativeScene(root, 0, { loadImmediately: true });
    });
    root.qualitativeCarouselInstalled = true;
  }

  const initialIndex = Number(root.dataset.initialSceneIndex || 0);
  const loadImmediately = root.hasAttribute("data-priority-load");
  const index = Number.isFinite(initialIndex) ? initialIndex : 0;
  if (installOptions.deferInitial) {
    const wrappedIndex = ((index % sceneOptions.length) + sceneOptions.length) % sceneOptions.length;
    select.selectedIndex = wrappedIndex;
    updateQualitativeCarouselHeader(root, sceneOptions[wrappedIndex], wrappedIndex, sceneOptions.length);
    return;
  }
  switchQualitativeScene(root, index, { loadImmediately });
}

function activateViewerRoot(root, options = {}) {
  if (root.syncedPointCloudPanel && activeViewerRoot === root) {
    return;
  }
  if (root.hasAttribute("data-qualitative-carousel")) {
    ensureQualitativeCarouselIndex(root).then(() => {
      installQualitativeCarousel(root, { deferInitial: true });
      const select = root.querySelector("[data-carousel-select]");
      const currentIndex = Math.max(0, select?.selectedIndex || 0);
      switchQualitativeScene(root, currentIndex, { loadImmediately: Boolean(options.loadImmediately) });
    });
    return;
  }
  initRoot(root, { loadImmediately: Boolean(options.loadImmediately) });
}

function installViewportLifecycle(root) {
  const priority = root.hasAttribute("data-priority-load");
  if (root.hasAttribute("data-qualitative-carousel")) {
    installQualitativeCarousel(root, { deferInitial: true });
  }
  const activateFromUserIntent = () => {
    clearViewerWaitingForLoad(root);
    activateViewerRoot(root, { loadImmediately: true });
  };
  root.addEventListener("click", activateFromUserIntent);
  root.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      activateFromUserIntent();
    }
  });
  if (priority) {
    activateViewerRoot(root, { loadImmediately: true });
    return;
  } else {
    setViewerWaitingForLoad(root);
    return;
  }
}

function installDeferredVideos() {
  for (const button of document.querySelectorAll("[data-youtube-src]")) {
    button.addEventListener("click", () => {
      const src = button.dataset.youtubeSrc;
      if (!src) {
        return;
      }
      const iframe = document.createElement("iframe");
      iframe.src = src;
      iframe.title = "Scaffold3D presentation video";
      iframe.loading = "lazy";
      iframe.allow = "accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share";
      iframe.referrerPolicy = "strict-origin-when-cross-origin";
      iframe.allowFullscreen = true;
      button.replaceWith(iframe);
    }, { once: true });
  }
}

for (const root of viewerRoots) {
  installViewportLifecycle(root);
}

installDeferredVideos();
