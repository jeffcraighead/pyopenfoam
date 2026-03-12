/**
 * PyOpenFOAM Web UI - Three.js 3D viewer and simulation control
 */

// ============================================================
// State
// ============================================================
const state = {
    modelId: null,
    caseId: null,
    simId: null,
    boundaries: [],
    scene: null,
    camera: null,
    renderer: null,
    controls: null,
    stlMesh: null,
    ws: null,
};

// ============================================================
// Initialization
// ============================================================
document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initDropZone();
    initBoundaryModal();
    initSimControls();
    initResultControls();
    checkHealth();
});

function initNavigation() {
    document.querySelectorAll('.nav-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
            btn.classList.add('active');
            document.getElementById(`panel-${btn.dataset.panel}`).classList.add('active');
        });
    });
}

async function checkHealth() {
    try {
        const res = await fetch('/api/health');
        const data = await res.json();
        const dot = document.getElementById('status-indicator');
        if (data.openfoam_available) {
            dot.className = 'status-dot status-ok';
            const accelLabel = data.acceleration_available
                ? `Accel: ${data.acceleration_backend}` : 'Accel: None';
            dot.title = `OpenFOAM: ${data.openfoam_install} | ${accelLabel} | ${data.platform}/${data.architecture}`;
        } else {
            dot.className = 'status-dot status-error';
            dot.title = 'OpenFOAM not found';
        }
        // Auto-enable and select acceleration if available
        if (data.acceleration_available) {
            const gpuCheckbox = document.getElementById('gpu-enabled');
            const gpuBackend = document.getElementById('gpu-backend');
            gpuCheckbox.disabled = false;
            gpuCheckbox.checked = true;
            gpuBackend.disabled = false;
            gpuBackend.value = data.acceleration_backend;
            // Show info text for Accelerate
            const accelInfo = document.getElementById('accel-info');
            if (accelInfo && data.acceleration_backend === 'accelerate') {
                accelInfo.style.display = 'block';
            }
        }
    } catch (e) {
        document.getElementById('status-indicator').className = 'status-dot status-error';
    }
}

// ============================================================
// File Upload & STL Viewer
// ============================================================
function initDropZone() {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('stl-file-input');

    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', e => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', e => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            uploadFile(e.dataTransfer.files[0]);
        }
    });
    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) uploadFile(fileInput.files[0]);
    });
}

async function uploadFile(file) {
    if (!file.name.toLowerCase().endsWith('.stl')) {
        alert('Please upload an .stl file');
        return;
    }

    const dropZone = document.getElementById('drop-zone');
    dropZone.innerHTML = '<p>Uploading and analyzing...</p>';

    const formData = new FormData();
    formData.append('file', file);

    try {
        const res = await fetch('/api/models/upload', { method: 'POST', body: formData });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        state.modelId = data.id;

        dropZone.innerHTML = `<p>Loaded: <strong>${data.filename}</strong></p>`;
        displayModelInfo(data);
        await loadSTLViewer(data.id);
    } catch (e) {
        dropZone.innerHTML = `<p style="color:red">Upload failed: ${e.message}</p>`;
    }
}

function displayModelInfo(data) {
    const infoPanel = document.getElementById('model-info');
    infoPanel.style.display = 'block';

    const a = data.analysis;
    document.getElementById('model-analysis').innerHTML = `
        <table>
            <tr><td>Faces</td><td>${a.num_faces.toLocaleString()}</td></tr>
            <tr><td>Vertices</td><td>${a.num_vertices.toLocaleString()}</td></tr>
            <tr><td>Watertight</td><td>${a.is_watertight ? 'Yes' : 'No'}</td></tr>
            ${a.volume ? `<tr><td>Volume</td><td>${a.volume.toExponential(3)} m³</td></tr>` : ''}
            <tr><td>Surface Area</td><td>${a.surface_area.toExponential(3)} m²</td></tr>
            <tr><td>Bounding Box</td><td>${a.bounding_box_size.map(v => v.toFixed(4)).join(' × ')} m</td></tr>
            <tr><td>Degenerate Faces</td><td>${a.has_degenerate_faces ? 'Yes (repaired)' : 'None'}</td></tr>
        </table>
    `;

    const regionsHtml = data.regions.slice(0, 10).map(r => `
        <div class="boundary-item">
            <span class="bc-name">${r.name}</span>
            <span class="bc-type">area: ${r.area.toExponential(2)}</span>
        </div>
    `).join('');
    document.getElementById('model-regions').innerHTML = regionsHtml || '<p>No large planar regions detected</p>';

    const openingsHtml = data.suggested_openings.map(r => `
        <div class="boundary-item">
            <span class="bc-name">${r.name}</span>
            <span class="bc-type">normal: [${r.normal.map(v => v.toFixed(2)).join(', ')}]</span>
        </div>
    `).join('');
    document.getElementById('model-openings').innerHTML = openingsHtml || '<p>No obvious openings detected</p>';
}

async function loadSTLViewer(modelId) {
    const container = document.getElementById('viewer-3d');
    container.innerHTML = '';

    // Initialize Three.js
    const width = container.clientWidth;
    const height = container.clientHeight || 500;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0f172a);

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.001, 1000);
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.1;

    // Lights
    const ambientLight = new THREE.AmbientLight(0x404040, 0.6);
    scene.add(ambientLight);
    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.8);
    dirLight1.position.set(1, 1, 1);
    scene.add(dirLight1);
    const dirLight2 = new THREE.DirectionalLight(0xffffff, 0.4);
    dirLight2.position.set(-1, -0.5, -1);
    scene.add(dirLight2);

    // Grid helper
    const gridHelper = new THREE.GridHelper(10, 20, 0x333333, 0x222222);
    scene.add(gridHelper);

    // Axes
    const axesHelper = new THREE.AxesHelper(2);
    scene.add(axesHelper);

    state.scene = scene;
    state.camera = camera;
    state.renderer = renderer;
    state.controls = controls;

    // Load geometry from API
    try {
        const res = await fetch(`/api/models/${modelId}/geometry`);
        const data = await res.json();

        const geometry = new THREE.BufferGeometry();
        const vertices = new Float32Array(data.vertices);
        const normals = new Float32Array(data.normals);
        const indices = new Uint32Array(data.faces);

        geometry.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
        geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
        geometry.setIndex(new THREE.BufferAttribute(indices, 1));

        const material = new THREE.MeshPhongMaterial({
            color: 0x3b82f6,
            specular: 0x111111,
            shininess: 50,
            side: THREE.DoubleSide,
            flatShading: false,
        });

        const mesh = new THREE.Mesh(geometry, material);
        scene.add(mesh);
        state.stlMesh = mesh;

        // Fit camera to model
        const box = new THREE.Box3().setFromObject(mesh);
        const center = box.getCenter(new THREE.Vector3());
        const size = box.getSize(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z);
        const fov = camera.fov * (Math.PI / 180);
        const distance = maxDim / (2 * Math.tan(fov / 2)) * 1.5;

        camera.position.set(center.x + distance * 0.5, center.y + distance * 0.3, center.z + distance);
        camera.lookAt(center);
        controls.target.copy(center);

        // Scale grid to model
        gridHelper.scale.set(maxDim / 10, 1, maxDim / 10);
    } catch (e) {
        console.error('Failed to load geometry:', e);
    }

    // Animation loop
    function animate() {
        requestAnimationFrame(animate);
        controls.update();
        renderer.render(scene, camera);
    }
    animate();

    // Handle resize
    const resizeObserver = new ResizeObserver(() => {
        const w = container.clientWidth;
        const h = container.clientHeight;
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
    });
    resizeObserver.observe(container);
}

// ============================================================
// Boundary Conditions
// ============================================================
function initBoundaryModal() {
    document.getElementById('add-boundary-btn').addEventListener('click', () => {
        document.getElementById('boundary-modal').style.display = 'flex';
    });
    document.getElementById('bc-cancel-btn').addEventListener('click', () => {
        document.getElementById('boundary-modal').style.display = 'none';
    });
    document.getElementById('bc-save-btn').addEventListener('click', addBoundary);

    // Show/hide velocity/pressure fields based on type
    document.getElementById('bc-type').addEventListener('change', e => {
        const isInlet = e.target.value.startsWith('inlet');
        const isWall = e.target.value.startsWith('wall');
        document.querySelectorAll('#bc-vx, #bc-vy, #bc-vz').forEach(el => {
            el.parentElement.style.display = (isInlet || e.target.value === 'freestream') ? '' : 'none';
        });
        document.getElementById('bc-pressure').parentElement.style.display =
            (e.target.value.includes('pressure') || e.target.value === 'freestream') ? '' : 'none';
    });

    document.getElementById('gpu-enabled').addEventListener('change', e => {
        document.getElementById('gpu-backend').disabled = !e.target.checked;
    });
}

function addBoundary() {
    const bc = {
        patch_name: document.getElementById('bc-patch-name').value,
        boundary_type: document.getElementById('bc-type').value,
        velocity: [
            parseFloat(document.getElementById('bc-vx').value) || 0,
            parseFloat(document.getElementById('bc-vy').value) || 0,
            parseFloat(document.getElementById('bc-vz').value) || 0,
        ],
        pressure: parseFloat(document.getElementById('bc-pressure').value) || 0,
    };

    if (!bc.patch_name) {
        alert('Please enter a patch name');
        return;
    }

    state.boundaries.push(bc);
    renderBoundaryList();
    document.getElementById('boundary-modal').style.display = 'none';

    // Clear form
    document.getElementById('bc-patch-name').value = '';
    document.getElementById('bc-vx').value = '0';
    document.getElementById('bc-vy').value = '0';
    document.getElementById('bc-vz').value = '0';
    document.getElementById('bc-pressure').value = '0';
}

function renderBoundaryList() {
    const list = document.getElementById('boundary-list');
    list.innerHTML = state.boundaries.map((bc, i) => `
        <div class="boundary-item">
            <span class="bc-name">${bc.patch_name}</span>
            <span class="bc-type">${bc.boundary_type.replace(/_/g, ' ')}</span>
            <button class="remove-btn" onclick="removeBoundary(${i})">×</button>
        </div>
    `).join('');
}

function removeBoundary(index) {
    state.boundaries.splice(index, 1);
    renderBoundaryList();
}

// ============================================================
// Case Creation
// ============================================================
document.getElementById('create-case-btn')?.addEventListener('click', createCase);

async function createCase() {
    const statusEl = document.getElementById('case-status');
    statusEl.innerHTML = '<p>Creating case...</p>';

    const spec = {
        name: `sim_${Date.now()}`,
        model_id: state.modelId,
        simulation_type: document.getElementById('sim-type').value,
        boundaries: state.boundaries,
        solver: {
            preset: getPresetFromSimType(document.getElementById('sim-type').value),
            turbulence_model: document.getElementById('turb-model').value,
            kinematic_viscosity: parseFloat(document.getElementById('viscosity').value),
            density: parseFloat(document.getElementById('density').value),
            end_time: parseFloat(document.getElementById('end-time').value),
            delta_t: 1,
            write_interval: parseFloat(document.getElementById('write-interval').value),
            n_processors: parseInt(document.getElementById('n-procs').value),
        },
        mesh: {
            surface_refinement_min: parseInt(document.getElementById('refine-min').value),
            surface_refinement_max: parseInt(document.getElementById('refine-max').value),
            n_surface_layers: parseInt(document.getElementById('n-layers').value),
            add_layers: true,
        },
        gpu: {
            enabled: document.getElementById('gpu-enabled').checked,
            backend: document.getElementById('gpu-backend').value,
            device_id: 0,
        },
    };

    try {
        const res = await fetch('/api/cases/create', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(spec),
        });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        state.caseId = data.id;

        let html = `<p style="color:green">Case created: ${data.id}</p>`;
        if (data.validation_issues.length) {
            html += '<ul>' + data.validation_issues.map(i => `<li style="color:orange">${i}</li>`).join('') + '</ul>';
        }
        statusEl.innerHTML = html;
        document.getElementById('run-sim-btn').disabled = false;
    } catch (e) {
        statusEl.innerHTML = `<p style="color:red">Failed: ${e.message}</p>`;
    }
}

function getPresetFromSimType(simType) {
    const map = {
        external_aerodynamics: 'external_aero',
        internal_flow: 'internal_flow',
        heat_transfer: 'heat_transfer',
        multiphase: 'multiphase_vof',
        compressible: 'steady_compressible',
    };
    return map[simType] || 'steady_incompressible';
}

// ============================================================
// Simulation Control
// ============================================================
function initSimControls() {
    document.getElementById('run-sim-btn').addEventListener('click', runSimulation);
    document.getElementById('cancel-sim-btn').addEventListener('click', cancelSimulation);
}

async function runSimulation() {
    if (!state.caseId) return;

    document.getElementById('run-sim-btn').style.display = 'none';
    document.getElementById('cancel-sim-btn').style.display = 'inline-block';
    document.getElementById('sim-progress').style.display = 'block';
    document.getElementById('residual-chart').style.display = 'block';
    document.getElementById('sim-log-container').style.display = 'block';

    try {
        const res = await fetch('/api/simulations/run', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ case_id: state.caseId }),
        });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        state.simId = data.id;

        // Connect WebSocket for live updates
        connectWebSocket(data.id);
        // Also poll for updates
        pollProgress(data.id);
    } catch (e) {
        document.getElementById('progress-text').textContent = `Failed: ${e.message}`;
    }
}

function connectWebSocket(simId) {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${protocol}//${window.location.host}/ws/simulation/${simId}`);
    state.ws = ws;

    ws.onmessage = (event) => {
        const progress = JSON.parse(event.data);
        updateProgress(progress);
    };

    ws.onclose = () => {
        state.ws = null;
    };
}

async function pollProgress(simId) {
    const poll = async () => {
        try {
            const res = await fetch(`/api/simulations/${simId}`);
            const data = await res.json();
            updateProgress(data.progress);

            // Update log
            const logRes = await fetch(`/api/simulations/${simId}/log`);
            const logData = await logRes.json();
            const logEl = document.getElementById('sim-log');
            if (logData.log) {
                logEl.textContent = typeof logData.log === 'string'
                    ? logData.log.slice(-5000)
                    : logData.log.slice(-50).join('\n');
                logEl.scrollTop = logEl.scrollHeight;
            }

            // Update residual chart
            const resRes = await fetch(`/api/simulations/${simId}/residuals`);
            const resData = await resRes.json();
            if (resData.residuals) drawResidualChart(resData.residuals);

            if (['completed', 'failed', 'cancelled'].includes(data.status)) {
                document.getElementById('cancel-sim-btn').style.display = 'none';
                if (data.status === 'completed') {
                    document.getElementById('progress-text').textContent = 'Simulation completed!';
                }
                return;  // Stop polling
            }
        } catch (e) {
            console.error('Poll error:', e);
        }
        setTimeout(poll, 3000);
    };
    poll();
}

function updateProgress(progress) {
    if (!progress || !progress.status) return;

    const pct = (progress.progress_fraction * 100).toFixed(1);
    document.getElementById('progress-fill').style.width = `${pct}%`;
    document.getElementById('progress-text').textContent =
        `${progress.status} - Time: ${progress.current_time}/${progress.end_time} (${pct}%)`;

    const statsHtml = `
        <div class="stat-card"><div class="value">${progress.status}</div><div class="label">Status</div></div>
        <div class="stat-card"><div class="value">${pct}%</div><div class="label">Progress</div></div>
        <div class="stat-card"><div class="value">${(progress.wall_time_seconds || 0).toFixed(0)}s</div><div class="label">Wall Time</div></div>
        ${progress.mesh_cells ? `<div class="stat-card"><div class="value">${progress.mesh_cells?.toLocaleString() || 'N/A'}</div><div class="label">Mesh Cells</div></div>` : ''}
    `;
    document.getElementById('progress-stats').innerHTML = statsHtml;
}

async function cancelSimulation() {
    if (!state.simId) return;
    await fetch(`/api/simulations/${state.simId}/cancel`, { method: 'POST' });
    if (state.ws) state.ws.send('cancel');
}

// ============================================================
// Residual Chart (Canvas-based, no external chart lib)
// ============================================================
function drawResidualChart(residuals) {
    const canvas = document.getElementById('residual-canvas');
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    const pad = { top: 20, right: 20, bottom: 40, left: 60 };

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);

    const fields = Object.keys(residuals);
    if (!fields.length) return;

    const colors = ['#ef4444', '#3b82f6', '#22c55e', '#f59e0b', '#a855f7', '#ec4899'];
    const allValues = fields.flatMap(f => residuals[f]).filter(v => v > 0);
    if (!allValues.length) return;

    const minVal = Math.max(Math.min(...allValues) * 0.5, 1e-10);
    const maxVal = Math.max(...allValues) * 2;
    const logMin = Math.log10(minVal);
    const logMax = Math.log10(maxVal);
    const maxLen = Math.max(...fields.map(f => residuals[f].length));

    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;

    // Grid
    ctx.strokeStyle = '#e5e7eb';
    ctx.lineWidth = 0.5;
    for (let exp = Math.ceil(logMin); exp <= Math.floor(logMax); exp++) {
        const y = pad.top + plotH * (1 - (exp - logMin) / (logMax - logMin));
        ctx.beginPath();
        ctx.moveTo(pad.left, y);
        ctx.lineTo(w - pad.right, y);
        ctx.stroke();
        ctx.fillStyle = '#6b7280';
        ctx.font = '11px sans-serif';
        ctx.textAlign = 'right';
        ctx.fillText(`1e${exp}`, pad.left - 5, y + 4);
    }

    // Plot lines
    fields.forEach((field, fi) => {
        const values = residuals[field];
        ctx.strokeStyle = colors[fi % colors.length];
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        values.forEach((v, i) => {
            if (v <= 0) return;
            const x = pad.left + (i / maxLen) * plotW;
            const y = pad.top + plotH * (1 - (Math.log10(v) - logMin) / (logMax - logMin));
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        });
        ctx.stroke();
    });

    // Legend
    fields.forEach((field, fi) => {
        const x = pad.left + fi * 100;
        ctx.fillStyle = colors[fi % colors.length];
        ctx.fillRect(x, h - 15, 12, 12);
        ctx.fillStyle = '#374151';
        ctx.font = '11px sans-serif';
        ctx.textAlign = 'left';
        ctx.fillText(field, x + 16, h - 5);
    });

    // Axes labels
    ctx.fillStyle = '#374151';
    ctx.font = '12px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Iteration', w / 2, h - 2);
}

// ============================================================
// Results
// ============================================================
function initResultControls() {
    document.getElementById('view-field-btn')?.addEventListener('click', viewFieldPlot);
    document.getElementById('export-zip-btn')?.addEventListener('click', () => exportResults('zip'));
    document.getElementById('export-vtk-btn')?.addEventListener('click', () => exportResults('vtk'));
    document.getElementById('export-residuals-btn')?.addEventListener('click', downloadResidualPlot);
}

async function viewFieldPlot() {
    if (!state.simId) return;
    const field = document.getElementById('result-field').value;
    const plane = document.getElementById('result-plane').value;
    const url = `/api/results/${state.simId}/field_plot?field_name=${field}&plane=${plane}`;

    try {
        const img = document.getElementById('field-plot-img');
        img.src = url;
        document.getElementById('field-plot-container').style.display = 'block';
    } catch (e) {
        console.error('Failed to load field plot:', e);
    }
}

function exportResults(format) {
    if (!state.simId) return;
    window.location.href = `/api/results/${state.simId}/export?format=${format}`;
}

async function downloadResidualPlot() {
    if (!state.simId) return;
    window.location.href = `/api/results/${state.simId}/residual_plot`;
}
