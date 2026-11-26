"""Home window. See docs/USER_GUIDE.md."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer, Signal
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPixmap,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.windows.dataset_page import DatasetPage
from app.windows.expand_page import ExpandPage
from app.windows.hy_splat_page import HySplatPage
from app.windows.panorama_page import PanoramaPage
from app.windows.traj_page import TrajPage
from engine.hyworld.argv import expand_argv, export_argv, hires_argv, stage_argv, train_loop_argv
from engine.hyworld.defaults import HELP_DATASET, HELP_EXPAND, HELP_SPLAT, HELP_TRAJECTORIES
from engine.hyworld.paths import gs_result, hy_root, latest_checkpoint, votion_dir
from engine.job import (
    REPO_ROOT,
    caption_argv,
    detect_fov_argv,
    download_argv,
    pano_argv,
    worker_env,
)
from engine.pano.defaults import HELP_PANORAMA
from engine.splat import defaults as D
from engine.pano.scene_io import scene_dir

STAGES = (
    "Home",
    "Panorama",
    "Trajectories",
    "Expand",
    "Dataset",
    "Splat",
)

HELP_HOME = """HOME
Download what this machine is missing, then work left to right: Panorama, Trajectories, Expand, Dataset, Splat.
Core is every stage. Core + optional adds Difix cleanup and Florence-2 captions.
Weight files land in models. Hub snapshots land in .hf_cache. SAM 3 is already in the install.

VotionSplat  3.0  Yik  MIT"""

LOG_IDLE = "STATUS // idle"


def _stops_the_job(text: str) -> bool:
    """True when this log line is why a running job ended."""
    low = text.lower()
    if "out of memory" in low or "cuda error" in low or "vram //" in low:
        return True
    if low.startswith("traceback"):
        return True
    if "acceleratorerror:" in low or "outofmemoryerror:" in low or "runtimeerror:" in low:
        return True
    if text.startswith("STATUS // stopped"):
        return True
    if text.startswith("STATUS // crashed") or text.startswith("STATUS // process error"):
        return True
    if text.startswith("STATUS // exit "):
        tail = text.removeprefix("STATUS // exit ").strip().split()[0]
        try:
            return int(tail) != 0
        except ValueError:
            return False
    return False

MANIFEST_PATH = REPO_ROOT / "tools" / "model_manifest.json"


def _read_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _snapshot_dir(root: Path, entry: dict) -> Path:
    if entry.get("local_dir"):
        return root / entry["local_dir"]
    org, name = entry["repo"].split("/", 1)
    folder = "models--" + org + "--" + name.replace("/", "--")
    return root / ".hf_cache" / "hub" / folder / "snapshots" / entry["revision"]


def _is_ready(root: Path, entry: dict) -> bool:
    kind = entry.get("kind")
    if kind in ("file", "url", "bundled"):
        path = root / entry["dest"]
        if not path.is_file():
            return False
        expected = entry.get("expected_bytes")
        if expected is None:
            return path.stat().st_size > 0
        return path.stat().st_size == int(expected)
    if kind == "snapshot":
        base = _snapshot_dir(root, entry)
        return all((base / rel).is_file() for rel in entry.get("check_files", []))
    return False


def gpu_names() -> list[str]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
        )
        return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    except Exception:
        return []


def _fmt_bytes(n: int) -> str:
    """Format a measured byte count. Does not invent a size."""
    value = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{n} B"


class StatCell(QFrame):
    def __init__(
        self,
        entry_id: str,
        name: str,
        value: str,
        state: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.entry_id = entry_id
        self._idle_value = value
        self._idle_state = state
        self.setObjectName("statCell")
        self.setProperty("class", "statCell")
        self.setFrameShape(QFrame.Shape.Box)
        self.setAccessibleName(f"{name} {value}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)
        title = QLabel(name)
        title.setWordWrap(True)
        title.setProperty("class", "statName")
        self.val = QLabel(value)
        self.val.setProperty("class", "statVal")
        self.bar = QProgressBar()
        self.bar.setObjectName("statBar")
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.hide()
        layout.addWidget(title)
        layout.addWidget(self.val)
        layout.addWidget(self.bar)
        self._apply_state(state)

    def _apply_state(self, state: str) -> None:
        self.val.setProperty("state", state)
        self.val.style().unpolish(self.val)
        self.val.style().polish(self.val)

    def set_status(self, value: str, state: str) -> None:
        self.val.setText(value)
        self.setAccessibleName(f"{self.entry_id} {value}")
        self._apply_state(state)

    def show_queued(self) -> None:
        self.bar.show()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.set_status("queued", "MISSING")

    def show_progress(self, n: int, total: int, pct: int) -> None:
        self.bar.show()
        if pct < 0 or total <= 0:
            self.bar.setRange(0, 0)
            if n > 0:
                self.set_status(f"downloading  {_fmt_bytes(n)}", "MISSING")
            else:
                self.set_status("downloading", "MISSING")
            return
        self.bar.setRange(0, 100)
        self.bar.setValue(min(100, max(0, pct)))
        self.set_status(f"{pct}%  {_fmt_bytes(n)} / {_fmt_bytes(total)}", "MISSING")

    def show_done(self, ready: bool) -> None:
        self.bar.setRange(0, 100)
        self.bar.setValue(100 if ready else 0)
        if ready:
            self.set_status("READY", "READY")
            self.bar.show()
        else:
            self.set_status(self._idle_value, self._idle_state)
            self.bar.hide()

    def hide_bar(self) -> None:
        self.bar.hide()
        self.set_status(self._idle_value, self._idle_state)


class JobStrip(QWidget):
    """Always-on background job bar — visible on every stage chip, not log-only."""

    requestStop = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("jobStrip")
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 4, 10, 4)
        row.setSpacing(8)
        self.lab = QLabel("idle")
        self.lab.setObjectName("jobStripLab")
        self.bar = QProgressBar()
        self.bar.setObjectName("jobBar")
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.pct = QLabel("")
        self.pct.setObjectName("jobStripPct")
        self.pct.setMinimumWidth(36)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("jobStripStop")
        self.btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop.clicked.connect(self.requestStop.emit)
        row.addWidget(self.lab, 1)
        row.addWidget(self.bar, 2)
        row.addWidget(self.pct)
        row.addWidget(self.btn_stop)

    def set_idle(self) -> None:
        self.lab.setText("idle")
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.pct.setText("")

    def set_busy(self, label: str, message: str = "") -> None:
        self.lab.setText(message or label)
        self.bar.setRange(0, 0)
        self.pct.setText("")

    def set_caption(self, message: str) -> None:
        text = message.strip()
        if text.startswith("STATUS //"):
            text = text[9:].strip()
        if text:
            self.lab.setText(text)

    def set_progress(self, current: int, total: int, pct: int, message: str = "") -> None:
        if message:
            self.set_caption(message)
        if pct < 0 or total <= 0:
            self.bar.setRange(0, 0)
            self.pct.setText("")
            return
        self.bar.setRange(0, 100)
        self.bar.setValue(min(100, max(0, pct)))
        self.pct.setText(f"{min(100, max(0, pct))}%")


class AppBanner(QWidget):
    """Wordmark strip at the top of the window. The art is 1920x250 and keeps a fixed height;
    past the art's right edge the strip is black so a wide window does not grow the banner."""

    HEIGHT = 150
    FADE = 96

    def __init__(self, pixmap: QPixmap):
        super().__init__()
        self.setObjectName("appBanner")
        self._src = pixmap
        self._pix = QPixmap()
        self._dpr = 0.0
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(0 if pixmap.isNull() else self.HEIGHT)

    def _scaled(self) -> QPixmap:
        dpr = self.devicePixelRatioF()
        if self._pix.isNull() or dpr != self._dpr:
            self._pix = self._src.scaledToHeight(
                round(self.HEIGHT * dpr), Qt.TransformationMode.SmoothTransformation
            )
            self._pix.setDevicePixelRatio(dpr)
            self._dpr = dpr
        return self._pix

    def paintEvent(self, _event) -> None:
        if self._src.isNull() or self.width() <= 0:
            return
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        pix = self._scaled()
        art_w = round(pix.width() / pix.devicePixelRatio())
        painter.drawPixmap(0, 0, pix)
        if self.width() > art_w:
            fade = QLinearGradient(art_w - self.FADE, 0, art_w, 0)
            fade.setColorAt(0.0, QColor(0, 0, 0, 0))
            fade.setColorAt(1.0, QColor(0, 0, 0, 255))
            painter.fillRect(art_w - self.FADE, 0, self.FADE, self.HEIGHT, fade)
        painter.end()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        from app.version import APP_NAME, APP_VERSION

        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.resize(1180, 760)
        self._proc: QProcess | None = None
        self._splat_view_proc: QProcess | None = None
        self._splat_view_buf = ""
        self._want_splat_view = False
        self._splat_view_stopping = False
        self._splat_view_bad: tuple[str, int] | None = None
        self._expect_kill = False
        self._out_buf = ""
        self._native_block = False
        self._stat_cells: dict[str, StatCell] = {}
        self._downloading = False
        self._florence_hub = ""
        self._florence_rev = ""
        self._job_label = ""
        self._stop_asked = False
        self._job_log = None
        self._ext_log: Path | None = None
        self._ext_pos = 0
        self._ext_buf = ""
        self._ext_step = ""
        self._ext_ready = False
        self._gpu_names = gpu_names()
        self._manifest = _read_manifest()

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_app_banner())
        outer.addWidget(self._build_brand())
        outer.addWidget(self._build_stages())
        self.job_strip = JobStrip()
        self.job_strip.requestStop.connect(self._stop_job)
        outer.addWidget(self.job_strip)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_pages())
        splitter.addWidget(self._build_drawers())
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([560, 180])
        outer.addWidget(splitter, 1)

        self._set_live("idle")
        self._refresh_status()
        self._append_log(LOG_IDLE)
        self._ext_timer = QTimer(self)
        self._ext_timer.setInterval(2000)
        self._ext_timer.timeout.connect(self._follow_external_expand)
        self._ext_timer.start()
        QTimer.singleShot(0, self._follow_external_expand)

    def _build_app_banner(self) -> QWidget:
        path = Path(__file__).resolve().parents[1] / "assets" / "banner.png"
        pixmap = QPixmap(str(path)) if path.is_file() else QPixmap()
        self._app_banner = AppBanner(pixmap)
        return self._app_banner

    def _build_brand(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("brandBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(10, 8, 10, 8)
        self.live = QLabel("idle")
        self.live.setObjectName("liveBadge")
        self.gpu_chip = QLabel(self._gpu_label())
        self.gpu_chip.setObjectName("metaChip")
        self.idx_chip = QLabel("GPU 0")
        self.idx_chip.setObjectName("metaChip")
        row.addWidget(self.live)
        row.addStretch(1)
        row.addWidget(self.gpu_chip)
        row.addWidget(self.idx_chip)
        return bar

    def _gpu_label(self) -> str:
        idx = int(self.cuda.value()) if hasattr(self, "cuda") else 0
        if 0 <= idx < len(self._gpu_names):
            return self._gpu_names[idx]
        if self._gpu_names:
            return self._gpu_names[0]
        return "GPU"

    def _build_stages(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("stageBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(6)
        self.stage_group = QButtonGroup(self)
        self.stage_group.setExclusive(True)
        self.stage_btns: list[QPushButton] = []
        for i, name in enumerate(STAGES):
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setProperty("class", "stageChip")
            font = btn.font()
            font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1)
            btn.setFont(font)
            self.stage_group.addButton(btn, i)
            self.stage_btns.append(btn)
            row.addWidget(btn)
        row.addStretch(1)
        self.stage_btns[0].setChecked(True)
        self.stage_group.idClicked.connect(self._on_stage)
        for btn in self.stage_btns:
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        return bar

    def _build_pages(self) -> QWidget:
        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_home())
        self.pano_page = PanoramaPage(lambda: self.scene.text())
        self.pano_page.requestJob.connect(self._on_pano_job)
        self.pano_page.requestStop.connect(self._stop_job)
        self.pages.addWidget(self.pano_page)
        self.traj_page = TrajPage(lambda: self.scene.text())
        self.traj_page.requestJob.connect(self._on_traj_job)
        self.traj_page.requestStop.connect(self._stop_job)
        self.pages.addWidget(self.traj_page)
        self.expand_page = ExpandPage(lambda: self.scene.text())
        self.expand_page.requestJob.connect(self._on_expand_job)
        self.expand_page.requestStop.connect(self._stop_job)
        self.pages.addWidget(self.expand_page)
        self.dataset_page = DatasetPage(lambda: self.scene.text())
        self.dataset_page.requestJob.connect(self._on_dataset_job)
        self.dataset_page.requestStop.connect(self._stop_job)
        self.pages.addWidget(self.dataset_page)
        self.splat_page = HySplatPage(lambda: self.scene.text())
        self.splat_page.requestJob.connect(self._on_splat_request)
        self.splat_page.requestStop.connect(self._stop_job)
        self.splat_page.controlLine.connect(self._on_splat_control)
        self.splat_page.logLine.connect(self._append_log)
        self.pages.addWidget(self.splat_page)
        return self.pages

    def _build_home(self) -> QWidget:
        page = QWidget()
        body = QHBoxLayout(page)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        rail = QWidget()
        rail.setObjectName("rail")
        rail.setFixedWidth(280)
        r = QVBoxLayout(rail)
        r.setContentsMargins(12, 12, 12, 14)
        r.setSpacing(4)

        r.addWidget(self._lab("Scene name"))
        self.scene = QLineEdit("alpine_01")
        self.scene.textChanged.connect(self._on_scene)
        r.addWidget(self.scene)

        r.addWidget(self._lab("Profile"))
        self.profile = QComboBox()
        self.profile.addItem("Quality")
        self.profile.addItem("Fast")
        self.profile.addItem("Scout")
        model = self.profile.model()
        model.item(1).setEnabled(False)
        model.item(2).setEnabled(False)
        model.item(1).setToolTip("Not in this build.")
        model.item(2).setToolTip("Not in this build.")
        r.addWidget(self.profile)
        self.profile.currentIndexChanged.connect(self._on_profile)

        r.addWidget(self._lab("CUDA device"))
        self.cuda = QSpinBox()
        self.cuda.setRange(0, max(0, len(self._gpu_names) - 1) if self._gpu_names else 7)
        self.cuda.setValue(0)
        self.cuda.valueChanged.connect(self._on_cuda)
        r.addWidget(self.cuda)

        r.addWidget(self._lab("Download set"))
        core_gb = sum(
            float(entry.get("size_gb") or 0)
            for entry in self._manifest["models"]
            if entry.get("group") == "core"
        )
        self.radio_core = QRadioButton(f"Core (required, about {core_gb:.0f} GB)")
        self.radio_all = QRadioButton("Core + optional (Difix, captions)")
        self.radio_core.setChecked(True)
        self.radio_core.toggled.connect(self._on_download_set)
        radios = QVBoxLayout()
        radios.setSpacing(4)
        radios.addWidget(self.radio_core)
        radios.addWidget(self.radio_all)
        r.addLayout(radios)

        btns = QHBoxLayout()
        self.btn_dl = QPushButton("Download models")
        self.btn_dl.setObjectName("btnPrimary")
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("btnGhost")
        self.btn_dl.clicked.connect(self._start_download)
        self.btn_stop.clicked.connect(self._stop_job)
        btns.addWidget(self.btn_dl)
        btns.addWidget(self.btn_stop)
        r.addLayout(btns)
        r.addStretch(1)

        view = QWidget()
        view.setObjectName("viewport")
        v = QVBoxLayout(view)
        v.setContentsMargins(12, 10, 12, 12)
        lbl = QLabel("Model status")
        lbl.setProperty("class", "viewLbl")
        v.addWidget(lbl)
        self.stat_host = QWidget()
        self.stat_host.setObjectName("statHost")
        self.stat_host.setStyleSheet("#statHost { background: transparent; }")
        host_lay = QVBoxLayout(self.stat_host)
        host_lay.setContentsMargins(0, 0, 0, 0)
        self.stat_grid = QGridLayout()
        self.stat_grid.setContentsMargins(0, 4, 0, 0)
        self.stat_grid.setSpacing(6)
        host_lay.addLayout(self.stat_grid)
        host_lay.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")
        scroll.viewport().setAutoFillBackground(False)
        scroll.setWidget(self.stat_host)
        v.addWidget(scroll, 1)
        note = QLabel("Green is ready. A missing core model blocks that stage.")
        note.setWordWrap(True)
        note.setProperty("class", "fHint")
        v.addWidget(note)

        body.addWidget(rail)
        body.addWidget(view, 1)
        return page

    def _lab(self, text: str) -> QLabel:
        lab = QLabel(text)
        lab.setProperty("class", "fLab")
        return lab

    def _build_drawers(self) -> QWidget:
        draws = QWidget()
        draws.setObjectName("draws")
        row = QHBoxLayout(draws)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)

        log_col = QVBoxLayout()
        log_col.setContentsMargins(0, 0, 0, 0)
        log_col.setSpacing(0)
        self.btn_log = QPushButton("Log")
        self.btn_log.setProperty("class", "drawToggle")
        self.btn_log.setCheckable(True)
        self.btn_log.setChecked(True)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setProperty("class", "logPane")
        self.log.setMinimumHeight(90)
        self.log.setMaximumHeight(168)
        self.log.document().setMaximumBlockCount(5000)
        self.btn_log.toggled.connect(self.log.setVisible)
        log_col.addWidget(self.btn_log)
        log_col.addWidget(self.log, 1)

        help_col = QVBoxLayout()
        help_col.setContentsMargins(0, 0, 0, 0)
        help_col.setSpacing(0)
        self.btn_help = QPushButton("Help")
        self.btn_help.setProperty("class", "drawToggle")
        self.btn_help.setCheckable(True)
        self.btn_help.setChecked(True)
        self.help = QTextEdit()
        self.help.setReadOnly(True)
        self.help.setProperty("class", "logPane")
        self.help.setMaximumHeight(168)
        self.help.setPlainText(HELP_HOME)
        self.btn_help.toggled.connect(self.help.setVisible)
        help_col.addWidget(self.btn_help)
        help_col.addWidget(self.help, 1)

        left = QWidget()
        left.setLayout(log_col)
        right = QWidget()
        right.setLayout(help_col)
        row.addWidget(left, 1)
        row.addWidget(right, 1)
        return draws

    def _on_stage(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        name = STAGES[index]
        if name == "Home":
            self.help.setPlainText(HELP_HOME)
        elif name == "Panorama":
            self.help.setPlainText(HELP_PANORAMA)
            self.pano_page.restore_view()
        elif name == "Trajectories":
            self.help.setPlainText(HELP_TRAJECTORIES)
            self.traj_page.restore_view()
        elif name == "Expand":
            self.help.setPlainText(HELP_EXPAND)
            self.expand_page.restore_view()
        elif name == "Dataset":
            self.help.setPlainText(HELP_DATASET)
            self.dataset_page.refresh()
        elif name == "Splat":
            self.help.setPlainText(HELP_SPLAT)
            self.splat_page.refresh()
            self._want_splat_view = True
            self._ensure_splat_view()
        if name != "Splat":
            self._want_splat_view = False
            self._stop_splat_view()

    def _on_download_set(self, _checked: bool) -> None:
        if self._downloading:
            return
        self._refresh_status()

    def _on_profile(self, index: int) -> None:
        if hasattr(self, "gen_page"):
            self.gen_page.set_quality(int(index) == 0)

    def _on_cuda(self, value: int) -> None:
        self.idx_chip.setText(f"GPU {value}")
        self.gpu_chip.setText(self._gpu_label())

    def _set_live(self, text: str) -> None:
        self.live.setText(text)
        self.live.setProperty("busy", "true" if text != "idle" else "false")
        self.live.style().unpolish(self.live)
        self.live.style().polish(self.live)

    def _append_log(self, text: str) -> None:
        body = text.rstrip("\n")
        if not body:
            return
        fatal = _stops_the_job(body)
        cursor = self.log.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.log.document().isEmpty():
            cursor.insertBlock()
        block = QTextBlockFormat()
        char = QTextCharFormat()
        if fatal:
            block.setBackground(QColor("#6b2418"))
            char.setForeground(QColor("#ffe8e0"))
            char.setFontWeight(QFont.Weight.DemiBold)
            self.btn_log.setChecked(True)
        else:
            char.setForeground(QColor("#8b9bb4"))
        lines = body.splitlines() or [body]
        cursor.setBlockFormat(block)
        cursor.setCharFormat(char)
        cursor.insertText(lines[0])
        for line in lines[1:]:
            cursor.insertBlock()
            cursor.setBlockFormat(block)
            cursor.setCharFormat(char)
            cursor.insertText(line)
        self.log.setTextCursor(cursor)
        self.log.ensureCursorVisible()

    def _download_set(self) -> str:
        return "core" if self.radio_core.isChecked() else "all"

    def _visible_models(self) -> list[dict]:
        models = self._manifest["models"]
        if self._download_set() == "core":
            return [entry for entry in models if entry.get("group") == "core"]
        return list(models)

    def _card_name(self, entry: dict) -> str:
        return f"{entry['label']}\n{entry['stage']} · {float(entry.get('size_gb') or 0):.2f} GB"

    def _refresh_status(self) -> None:
        while self.stat_grid.count():
            item = self.stat_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._stat_cells = {}
        grid_row = 0
        col = 0
        group = ""
        for entry in self._visible_models():
            if entry.get("group") != group:
                group = entry.get("group") or ""
                title = QLabel("Core" if group == "core" else "Optional")
                title.setProperty("class", "viewLbl")
                self.stat_grid.addWidget(title, grid_row, 0, 1, 2)
                grid_row += 1
                col = 0
            ready = _is_ready(REPO_ROOT, entry)
            value = "READY" if ready else f"MISSING_{entry['id']}"
            state = "READY" if ready else "MISSING"
            cell = StatCell(entry["id"], self._card_name(entry), value, state)
            self._stat_cells[entry["id"]] = cell
            self.stat_grid.addWidget(cell, grid_row, col)
            col += 1
            if col == 2:
                col = 0
                grid_row += 1

    def _set_download_controls(self, enabled: bool) -> None:
        self.radio_core.setEnabled(enabled)
        self.radio_all.setEnabled(enabled)
        self.btn_dl.setEnabled(enabled)

    def _arm_download_bars(self) -> None:
        for entry in self._visible_models():
            cell = self._stat_cells.get(entry["id"])
            if cell is None:
                continue
            if cell._idle_state == "READY":
                continue
            cell.show_queued()

    def _handle_progress_line(self, line: str) -> None:
        parts = line.split("\t")
        if len(parts) < 3:
            return
        if parts[1] == "job":
            try:
                current = int(parts[2])
                total = int(parts[3]) if len(parts) > 3 else 0
                pct = int(parts[4]) if len(parts) > 4 else (-1 if total <= 0 else 0)
            except ValueError:
                return
            msg = parts[5] if len(parts) > 5 else ""
            self.job_strip.set_progress(current, total, pct, msg)
            page = self._hy_page(self._job_label)
            if page is not None:
                page.on_progress(self._job_label, current, total, pct, msg)
            return
        file_id = parts[1]
        cell = self._stat_cells.get(file_id)
        kind = parts[2]
        if kind == "start":
            total = int(parts[3]) if len(parts) > 3 else 0
            if cell is not None:
                cell.show_progress(0, total, 0 if total else -1)
            self.job_strip.set_progress(0, total, 0 if total else -1, f"download {file_id}")
            return
        if kind == "done":
            if cell is not None:
                cell.show_done(ready=True)
            self.job_strip.set_progress(1, 1, 100, f"download {file_id}")
            return
        if kind == "fail":
            if cell is not None:
                cell.show_done(ready=False)
            self.job_strip.set_caption(f"download {file_id} failed")
            return
        if len(parts) < 5:
            return
        try:
            n = int(parts[2])
            total = int(parts[3])
            pct = int(parts[4])
        except ValueError:
            return
        if cell is not None:
            cell.show_progress(n, total, pct)
        self.job_strip.set_progress(n, total, pct, f"download {file_id}")

    def _handle_worker_line(self, line: str) -> None:
        raw = line.rstrip("\r")
        if not raw:
            return
        if raw.startswith("PROGRESS\t"):
            self._handle_progress_line(raw)
            return
        if raw.startswith("FLORENCE_HUB\t"):
            self._florence_hub = raw.split("\t", 1)[1].strip()
            self._append_log(raw)
            return
        if raw.startswith("FLORENCE_REV\t"):
            self._florence_rev = raw.split("\t", 1)[1].strip()
            self._append_log(raw)
            return
        if raw.startswith("CAPTION\t"):
            self.pano_page.apply_caption(raw.split("\t", 1)[1])
            self._write_florence_pin()
            self._append_log(raw)
            return
        if raw.startswith("HFOV\t"):
            try:
                self.pano_page.apply_hfov(float(raw.split("\t", 1)[1]))
            except ValueError:
                self._append_log(f"STATUS // bad h_fov line {raw}")
                return
            self._append_log(raw)
            return
        if raw.startswith("PANO\t"):
            self.pano_page.apply_pano(raw.split("\t", 1)[1])
            self._append_log(raw)
            return
        if raw.startswith("SPLAT\t"):
            parts = raw.split("\t")
            kind = parts[1] if len(parts) > 1 else ""
            self.splat_page.on_splat_line(parts)
            if kind == "step" and len(parts) >= 4:
                try:
                    cur, total = int(parts[2]), int(parts[3])
                    self.job_strip.set_progress(cur, total, int(round(100 * cur / max(total, 1))), f"splat {cur}/{total}")
                except ValueError:
                    pass
            self._log_splat_line(parts, raw)
            return
        if raw.startswith("WAN\t") or raw.startswith("HIRES\t"):
            self._append_log(raw)
            return
        if raw.startswith("HY\t"):
            parts = raw.split("\t")
            page = self._hy_page(self._job_label)
            if page is not None:
                page.on_hy_line(parts)
            if len(parts) > 1 and parts[1] in ("warn", "aligned"):
                self._append_log(raw)
            return
        if raw.startswith("STATUS //") and self._job_running():
            self.job_strip.set_caption(raw)
        self._append_log(raw)

    def _write_florence_pin(self) -> None:
        """Record Hub id + revision after the first successful caption. Do not invent a fork."""
        hub = (self._florence_hub or "").strip()
        if not hub:
            return
        try:
            data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            revision = (self._florence_rev or "").strip()
            for entry in data.get("models", []):
                if entry.get("id") == "florence":
                    entry["repo"] = hub
                    if revision:
                        entry["revision"] = revision
                    break
            MANIFEST_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            self._append_log(f"STATUS // florence pin written {hub} rev={self._florence_rev}")
        except Exception as exc:
            self._append_log(f"STATUS // florence pin write failed: {exc}")

    def _on_pano_job(self, args: list[str]) -> None:
        if args and args[0] == "__caption__":
            self._start_job(caption_argv(args[1]), "caption")
            return
        if args and args[0] == "__detect_fov__":
            self._start_job(detect_fov_argv(args[1]), "detect_fov")
            return
        self._start_job(pano_argv(args), "pano")

    # 10-step telemetry (step / loss / psnr / its / vram / fps / gaussians) stays in the
    # HUD; the log drawer gets controller events, checkpoints, exports, errors, state.
    _SPLAT_LOG_KINDS = ("ctl", "ckpt", "ply", "error", "state", "strategy", "budget", "shm")
    _HY_LABELS = ("hy_plan", "hy_render", "hy_expand", "hy_align", "hy_hires", "hy_gsdata", "hy_train", "hy_export")
    _HY_OWNER = {"hy_plan": "traj_page", "hy_render": "traj_page", "hy_expand": "expand_page",
                 "hy_align": "expand_page", "hy_hires": "expand_page", "hy_gsdata": "dataset_page",
                 "hy_train": "splat_page", "hy_export": "splat_page"}

    def _hy_pages(self) -> list:
        names = ("traj_page", "expand_page", "dataset_page", "splat_page")
        return [getattr(self, name) for name in names if hasattr(self, name)]

    def _hy_page(self, label: str):
        name = self._HY_OWNER.get(label)
        return getattr(self, name, None) if name else None

    def _start_hy(self, argv: list[str], label: str) -> bool:
        if not self._start_job(argv, label):
            return False
        for page in self._hy_pages():
            page.on_job_started(label)
        return True

    def _log_splat_line(self, parts: list[str], raw: str) -> None:
        kind = parts[1] if len(parts) > 1 else ""
        if kind == "cameras":
            try:
                payload = "\t".join(parts[2:]) if len(parts) > 2 else "[]"
                n = len(json.loads(payload))
            except ValueError:
                n = 0
            self._append_log(f"SPLAT\tcameras\t{n} training views")
        elif kind in self._SPLAT_LOG_KINDS:
            self._append_log(raw)

    def _on_splat_control(self, line: str) -> None:
        """Splat page -> active splat worker stdin (VIEW / PAUSE / RESUME)."""
        proc = None
        if self._job_running() and self._job_label in ("splat", "hy_train"):
            proc = self._proc
        elif self._splat_view_running():
            proc = self._splat_view_proc
        if proc is None:
            return
        try:
            proc.write((line.rstrip("\n") + "\n").encode("utf-8"))
        except Exception as exc:
            self._append_log(f"STATUS // splat control write failed: {exc}")

    def _splat_view_running(self) -> bool:
        return (
            self._splat_view_proc is not None
            and self._splat_view_proc.state() != QProcess.ProcessState.NotRunning
        )

    def _stop_splat_view(self) -> None:
        proc = self._splat_view_proc
        if proc is None:
            return
        self._splat_view_stopping = True
        self._splat_view_proc = None
        self._splat_view_buf = ""
        if hasattr(self, "splat_page"):
            self.splat_page.on_worker_finished()
        if proc.state() != QProcess.ProcessState.NotRunning:
            try:
                proc.write(b"STOP\n")  # lets the worker unlink its shared memory and persist the camera
            except Exception:
                pass
            if not proc.waitForFinished(1500):
                proc.kill()
                proc.waitForFinished(4000)
        self._splat_view_stopping = False

    def _ensure_splat_view(self) -> None:
        if not hasattr(self, "splat_page"):
            return
        if not self._want_splat_view or self._job_running() or self._splat_view_running():
            return
        scene = self.scene.text()
        ckpt = latest_checkpoint(scene)
        if ckpt is None or self._ckpt_key(ckpt) == self._splat_view_bad:
            return
        argv = stage_argv("view_ckpt", ["--result_dir", str(gs_result(scene)).replace("\\", "/")])
        proc = QProcess(self)
        proc.setWorkingDirectory(str(REPO_ROOT))
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        for key, val in worker_env(int(self.cuda.value())).items():
            env.insert(key, val)
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self._on_splat_view_out)
        proc.finished.connect(self._on_splat_view_finished)
        self._splat_view_proc = proc
        self._splat_view_buf = ""
        self.splat_page.on_worker_started("view")
        proc.start(argv[0], argv[1:])

    def _on_splat_view_out(self) -> None:
        if self._splat_view_proc is None:
            return
        data = bytes(self._splat_view_proc.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        self._splat_view_buf += data.replace("\r\n", "\n").replace("\r", "\n")
        while "\n" in self._splat_view_buf:
            line, self._splat_view_buf = self._splat_view_buf.split("\n", 1)
            raw = line.strip()
            if not raw:
                continue
            if raw.startswith("SPLAT\t"):
                parts = raw.split("\t")
                self.splat_page.on_splat_line(parts)
                if parts[1:2] != ["fps"]:
                    self._log_splat_line(parts, raw)
            elif raw.startswith("STATUS //") or "Error" in raw or raw.startswith("Traceback"):
                self._append_log(raw)

    @staticmethod
    def _ckpt_key(path: Path) -> tuple[str, int]:
        try:
            return str(path), path.stat().st_mtime_ns
        except OSError:
            return str(path), 0

    def _on_splat_view_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._splat_view_proc = None
        self._splat_view_buf = ""
        if hasattr(self, "splat_page"):
            self.splat_page.on_worker_finished()
        if self._splat_view_stopping:
            return
        if code != 0 or status == QProcess.ExitStatus.CrashExit:
            ckpt = latest_checkpoint(self.scene.text())
            self._splat_view_bad = self._ckpt_key(ckpt) if ckpt is not None else None
            self._append_log(f"STATUS // viewer exited {code}; it retries when a new checkpoint is saved")
            return
        if self._want_splat_view and not self._job_running():
            QTimer.singleShot(500, self._ensure_splat_view)

    def _on_traj_job(self, args: list) -> None:
        kind = args[0] if args else ""
        scene = args[1] if len(args) > 1 else self.scene.text()
        root = str(hy_root(scene))
        if kind == "__hy_plan__":
            head = ["--scene", scene, "--scene-type", (args[2] if len(args) > 2 else "") or "auto"]
            if len(args) > 3 and args[3] == "1":
                head.append("--fresh")
            flags = [str(a) for a in args[4:]]
            self._start_hy(stage_argv("traj_generate", ["--target_path", root, *flags], head), "hy_plan")
        elif kind == "__hy_render__":
            self._start_hy(stage_argv("traj_render", ["--target_path", root]), "hy_render")

    def _on_expand_job(self, args: list) -> None:
        kind = args[0] if args else ""
        scene = args[1] if len(args) > 1 else self.scene.text()
        if kind == "__hy_hires__":
            from engine.hyworld.hires import PYTHON

            if not PYTHON.is_file():
                self._append_log(f"STATUS // HiRes needs {PYTHON}")
                return
            only = args[2] if len(args) > 2 else ""
            restart = len(args) > 3 and args[3] == "1"
            level = args[4] if len(args) > 4 else "auto"
            try:
                scale = int(args[5]) if len(args) > 5 else 2
            except ValueError:
                scale = 2
            self._start_hy(
                hires_argv(scene, only=only, resume=not restart, level=level, scale=scale), "hy_hires"
            )
            return
        if kind == "__hy_align__":
            self._start_hy(stage_argv("align_bank", ["--target_path", str(hy_root(scene))]), "hy_align")
            return
        only = args[2] if len(args) > 2 else ""
        restart = len(args) > 3 and args[3] == "1"
        level = args[4] if len(args) > 4 else "auto"
        self._start_hy(expand_argv(scene, only=only, resume=not restart, level=level), "hy_expand")

    def _on_dataset_job(self, args: list) -> None:
        scene = args[1] if len(args) > 1 else self.scene.text()
        self._start_hy(
            stage_argv("gen_gs_data", [
                "--root_path", str(hy_root(scene)), "--save_normal", "--split_sky",
                "--pano_density_mult", args[2] if len(args) > 2 else "2",
                "--polar_up_density_mult", args[3] if len(args) > 3 else "4",
            ]),
            "hy_gsdata",
        )

    def _on_splat_request(self, args: list) -> None:
        kind = args[0] if args else ""
        scene = args[1] if len(args) > 1 else self.scene.text()
        if kind == "__hy_export__":
            color_space = args[2] if len(args) > 2 else D.COLOR_SPACE_DEFAULT
            soften = (args[3] if len(args) > 3 else "1") != "0"
            self._start_hy(export_argv(scene, color_space, soften), "hy_export")
        elif kind == "__hy_train__":
            self._on_hy_train(args)
        elif kind == "__hy_train_continue__":
            scene = args[1] if len(args) > 1 else self.scene.text()
            self._start_hy(train_loop_argv(scene, cont=True), "hy_train")

    def _kill_tree(self, proc: QProcess) -> None:
        subprocess.run(
            ["taskkill", "/PID", str(proc.processId()), "/T", "/F"],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        proc.kill()

    def _on_hy_train(self, args: list) -> None:
        scene = args[1] if len(args) > 1 else self.scene.text()
        try:
            count = max(100, int(args[2])) if len(args) > 2 else 8000
        except ValueError:
            count = 8000
        mesh = len(args) > 3 and args[3] == "1"
        difix = len(args) > 4 and args[4] == "1"
        frames = args[5] if len(args) > 5 and args[5] else "expand"
        self._start_hy(train_loop_argv(scene, steps=count, mesh=mesh, difix=difix, frames=frames), "hy_train")

    def _show_stage(self, name: str) -> None:
        if name not in STAGES:
            return
        index = STAGES.index(name)
        if index < len(self.stage_btns):
            self.stage_btns[index].setChecked(True)
        self._on_stage(index)

    def _on_scene(self, _text: str) -> None:
        if hasattr(self, "pano_page"):
            self.pano_page.restore_view()
        if hasattr(self, "traj_page"):
            self.traj_page.refresh()
        if hasattr(self, "expand_page"):
            self.expand_page.refresh()
        if hasattr(self, "dataset_page"):
            self.dataset_page.refresh()
        if hasattr(self, "splat_page"):
            self.splat_page.refresh()
        self._stop_splat_view()
        self._ensure_splat_view()

    def _job_running(self) -> bool:
        return self._proc is not None and self._proc.state() != QProcess.ProcessState.NotRunning

    def _start_download(self) -> None:
        self._start_job(download_argv(self._download_set()), "download")

    def _start_job(self, argv: list[str], label: str) -> bool:
        if self._job_running():
            self._append_log("STATUS // busy — Stop the current job first")
            return False
        self._stop_splat_view()
        self._out_buf = ""
        self._native_block = False
        self._refresh_status()
        self._downloading = label == "download"
        if self._downloading:
            self._arm_download_bars()
            self._set_download_controls(False)
        proc = QProcess(self)
        proc.setWorkingDirectory(str(REPO_ROOT))
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        for key, val in worker_env(int(self.cuda.value())).items():
            env.insert(key, val)
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self._on_proc_out)
        proc.finished.connect(self._on_proc_finished)
        proc.errorOccurred.connect(self._on_proc_error)
        self._proc = proc
        self._job_label = label
        self._stop_asked = False
        self._open_job_log(label)
        program, args = argv[0], argv[1:]
        self._set_live(label)
        self._expect_kill = False
        self.job_strip.set_busy(label, f"{label} running")
        self._append_log(f"STATUS // start {label}: {program} {' '.join(args)}")
        proc.start(program, args)
        return True

    def _on_proc_out(self) -> None:
        if self._proc is None:
            return
        data = bytes(self._proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        if self._job_log is not None:
            self._job_log.write(data.replace("\r\n", "\n"))
            self._job_log.flush()
        self._out_buf += data.replace("\r\n", "\n").replace("\r", "\n")
        while "\n" in self._out_buf:
            line, self._out_buf = self._out_buf.split("\n", 1)
            if any(token in line for token in ("DLL load failed", "WinError 4551", "WinError 1260", "WinError 225")):
                self._native_block = True
            self._handle_worker_line(line)

    def _on_proc_error(self, error: QProcess.ProcessError) -> None:
        if self._expect_kill:
            return
        self._append_log(f"STATUS // stopped — process error {error.name}")

    def _open_job_log(self, label: str) -> None:
        self._close_job_log()
        if not label.startswith("hy_"):
            return
        try:
            folder = votion_dir(self.scene.text()) / "logs"
            folder.mkdir(parents=True, exist_ok=True)
            self._job_log = open(folder / f"{label}.log", "w", encoding="utf-8", errors="replace")
        except OSError:
            self._job_log = None

    def _close_job_log(self) -> None:
        if self._job_log is not None:
            try:
                self._job_log.close()
            except OSError:
                pass
            self._job_log = None

    def _on_proc_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._close_job_log()
        if self._out_buf:
            if any(token in self._out_buf for token in ("DLL load failed", "WinError 4551", "WinError 1260", "WinError 225")):
                self._native_block = True
            self._handle_worker_line(self._out_buf)
            self._out_buf = ""
        if self._expect_kill:
            self._append_log("STATUS // cancelled")
        elif status == QProcess.ExitStatus.CrashExit:
            self._append_log("STATUS // stopped — crashed")
        elif code != 0:
            self._append_log(f"STATUS // stopped — exit {code}")
        else:
            self._append_log("STATUS // exit 0")
        if code != 0 and self._native_block and not self._expect_kill:
            self._append_log("STATUS // a program file could not load. Run Start > VotionSplat system check.")
            self._offer_system_check()
        label = self._job_label
        cancelled = self._expect_kill
        self._expect_kill = False
        self._downloading = False
        self._job_label = ""
        self._set_download_controls(True)
        self._set_live("idle")
        self.job_strip.set_idle()
        self._refresh_status()
        self._proc = None
        if label in self._HY_LABELS:
            for page in self._hy_pages():
                page.on_job_finished(label, 1 if cancelled else code)
        self._ensure_splat_view()

    def _offer_system_check(self) -> None:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("VotionSplat")
        box.setText("A program file could not load. Run the system check for the details.")
        run = box.addButton("Run system check", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if box.clickedButton() is run:
            self._run_system_check()

    def _run_system_check(self) -> None:
        runtime = REPO_ROOT / "runtime" / "python312" / "python.exe"
        program = str(runtime if runtime.is_file() else Path(sys.executable))
        doctor = REPO_ROOT / "tools" / "installer" / "doctor.py"
        QProcess.startDetached(
            program,
            [str(doctor), "--app-dir", str(REPO_ROOT), "--mode", "full", "--open"],
            str(REPO_ROOT),
        )

    def _external_expand_log(self) -> Path | None:
        found = list((REPO_ROOT / "outputs").glob("*/hyworld/_votion/logs/hy_expand_kept.log"))
        if not found:
            return None
        return max(found, key=lambda path: path.stat().st_mtime)

    def _follow_external_expand(self) -> None:
        """Show an expand job that was started outside this window."""
        if self._job_running():
            return
        path = self._external_expand_log()
        if path is None:
            return
        if path != self._ext_log:
            self._ext_log = path
            self._ext_pos = 0
            self._ext_buf = ""
            self._ext_step = ""
            self._ext_ready = False
        if not self._ext_ready:
            self._post_external_expand(path)
            self._ext_ready = True
            self._ext_pos = path.stat().st_size
            return
        size = path.stat().st_size
        if size < self._ext_pos:
            self._ext_pos = 0
        if size > self._ext_pos:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                handle.seek(self._ext_pos)
                self._ext_buf += handle.read()
                self._ext_pos = handle.tell()
            while "\n" in self._ext_buf:
                line, self._ext_buf = self._ext_buf.split("\n", 1)
                self._post_external_line(line)
        self._post_external_step(path.with_name("hy_expand_kept.err"))

    def _post_external_expand(self, path: Path) -> None:
        scene = path.parents[3].name
        if hasattr(self, "scene") and self.scene.text().strip() != scene:
            self.scene.setText(scene)
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = [raw.strip() for raw in text.splitlines() if raw.strip()]
        if lines and lines[-1].startswith("STATUS // hyworld expand done"):
            self._append_log("STATUS // the saved expand log already finished")
            return
        order: list[str] = []
        state: dict[str, str] = {}
        lines_for_page: list[str] = []
        for raw in text.splitlines():
            if not raw.startswith("HY\t"):
                continue
            parts = raw.split("\t")
            if len(parts) < 4 or parts[1] != "state":
                if len(parts) > 1 and parts[1] == "queue":
                    lines_for_page.append(raw)
                continue
            ident, kind = parts[2], parts[3]
            if ident not in state:
                order.append(ident)
            if kind == "done" and len(parts) > 5:
                try:
                    state[ident] = f"done  {float(parts[4]) / 60.0:.0f} min  {parts[5]} GB"
                except ValueError:
                    state[ident] = "done"
            else:
                state[ident] = kind
            lines_for_page.append(raw)
        page = self.expand_page
        page.on_job_started("hy_expand")
        for raw in lines_for_page:
            page.on_hy_line(raw.split("\t"))
        self._set_live("hy_expand")
        self.job_strip.set_busy("hy_expand", "expand kept paths")
        self._append_log("STATUS // expand kept paths is running. This window is following its log.")
        for ident in order:
            self._append_log(f"STATUS // {ident}  {state[ident]}")
        self._post_external_step(path.with_name("hy_expand_kept.err"))

    def _post_external_line(self, raw: str) -> None:
        line = raw.rstrip("\r")
        if not line or line.startswith("STATUS // UMT5") or line.startswith("STATUS // text encoder"):
            return
        if line.startswith("HY\t"):
            parts = line.split("\t")
            self.expand_page.on_hy_line(parts)
            if len(parts) > 3 and parts[1] == "state":
                extra = ""
                if parts[3] == "done" and len(parts) > 5:
                    try:
                        extra = f"  {float(parts[4]) / 60.0:.0f} min  {parts[5]} GB"
                    except ValueError:
                        extra = ""
                self._append_log(f"STATUS // {parts[2]}  {parts[3]}{extra}")
                if parts[3] == "done":
                    self.job_strip.set_caption(f"done {parts[2]}")
            return
        if line.startswith("PROGRESS\t"):
            self._job_label = "hy_expand"
            self._handle_progress_line(line)
            if not self._job_running():
                self._job_label = ""
            return
        if line.startswith("STATUS // hyworld expand done"):
            self.expand_page.on_job_finished("hy_expand", 0)
            self._set_live("idle")
            self.job_strip.set_idle()
        if line.startswith("STATUS //"):
            self._append_log(line)

    def _post_external_step(self, err: Path) -> None:
        if not err.is_file():
            return
        text = err.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
        steps = [part.strip() for part in text.splitlines() if "%|" in part]
        step = steps[-1] if steps else ""
        if not step or step == self._ext_step:
            return
        self._ext_step = step
        self._append_log(f"STATUS // {step}")
        self.job_strip.set_caption(step)

    def _stop_job(self) -> None:
        if not self._job_running() or self._proc is None:
            if self._ext_ready and self.live.text() == "hy_expand":
                self._append_log("STATUS // this expand is running outside the window, so Stop does not end it")
            else:
                self._append_log("STATUS // idle (nothing to stop)")
            return
        if self._job_label == "hy_train" and not self._stop_asked:
            self._stop_asked = True
            self._append_log("STATUS // saving a checkpoint, then stopping. Press Stop again to kill now.")
            self._proc.write(b"STOP\n")
            QTimer.singleShot(90000, self._kill_if_stop_asked)
            return
        self._expect_kill = True
        self._append_log("STATUS // cancel — killing subprocess")
        if self._job_label == "hy_train":
            self._kill_tree(self._proc)
        else:
            self._proc.kill()

    def _kill_if_stop_asked(self) -> None:
        if self._stop_asked and self._job_running() and self._job_label == "hy_train" and self._proc is not None:
            self._expect_kill = True
            self._kill_tree(self._proc)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._want_splat_view = False
        self._stop_splat_view()
        if self._job_running() and self._proc is not None:
            self._proc.kill()
            self._proc.waitForFinished(2000)
        super().closeEvent(event)
