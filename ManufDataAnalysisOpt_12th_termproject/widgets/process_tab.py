from __future__ import annotations

from importlib import import_module
import tkinter as tk
from tkinter import ttk

from cv2.typing import MatLike

from gui_utils import bgr_to_photo, fit_image, make_corner_steps


ImageArray = MatLike


class ProcessTab(ttk.Frame):
    def __init__(self, parent: tk.Widget) -> None:
        super().__init__(parent)
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        self.photo_refs: list[tk.PhotoImage] = []
        self.process_views: list[list[tuple[str, ImageArray]]] = []
        self.image_labels: list[list[ttk.Label]] = []
        self.scroll_canvases: list[tk.Canvas] = []
        self.scroll_windows: list[int] = []
        self.notebook.bind("<<NotebookTabChanged>>", lambda _event: self.render_active_tab())
        self.bind("<Configure>", lambda _event: self.render_active_tab())

    def show_process(self, image_bgr: ImageArray) -> None:
        for tab_id in self.notebook.tabs():
            self.notebook.forget(tab_id)
        self.photo_refs.clear()
        self.process_views.clear()
        self.image_labels.clear()
        self.scroll_canvases.clear()
        self.scroll_windows.clear()

        detector = import_module("chip_corner_detector")
        for name, mode, origin, crop in detector.corner_crop_infos(image_bgr):
            frame = ttk.Frame(self.notebook)
            self.notebook.add(frame, text=name)
            canvas = tk.Canvas(frame, bg="#e5e7eb", highlightthickness=0)
            xbar = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=canvas.xview)
            canvas.configure(xscrollcommand=xbar.set)
            canvas.pack(fill=tk.BOTH, expand=True, side=tk.TOP)
            xbar.pack(fill=tk.X, side=tk.BOTTOM)

            content = ttk.Frame(canvas)
            window_id = canvas.create_window((0, 0), window=content, anchor=tk.NW)
            views = make_corner_steps(image_bgr, crop, mode, origin)
            labels: list[ttk.Label] = []
            for idx, (title, _img) in enumerate(views):
                card = ttk.Frame(content)
                card.grid(row=0, column=idx, sticky="ns", padx=8, pady=8)
                ttk.Label(card, text=title).pack(anchor=tk.W)
                label = ttk.Label(card, anchor=tk.CENTER)
                label.pack(fill=tk.BOTH, expand=True)
                labels.append(label)

            content.bind(
                "<Configure>",
                lambda _event, tab_canvas=canvas: tab_canvas.configure(scrollregion=tab_canvas.bbox("all")),
            )
            canvas.bind(
                "<Configure>",
                lambda _event, tab_canvas=canvas, tab_window=window_id: self._handle_canvas_resize(tab_canvas, tab_window),
            )
            frame.bind("<Configure>", lambda _event: self.render_active_tab())
            self.process_views.append(views)
            self.image_labels.append(labels)
            self.scroll_canvases.append(canvas)
            self.scroll_windows.append(window_id)
        self.after_idle(self.render_active_tab)

    def _handle_canvas_resize(self, canvas: tk.Canvas, window_id: int) -> None:
        canvas.itemconfigure(window_id, height=max(1, canvas.winfo_height()))
        canvas.configure(scrollregion=canvas.bbox("all"))
        self.render_active_tab()

    def render_active_tab(self) -> None:
        current = self.notebook.index("current") if self.notebook.tabs() else None
        if current is None or current >= len(self.process_views):
            return
        labels = self.image_labels[current]
        if not labels or current >= len(self.scroll_canvases):
            return

        self.update_idletasks()
        canvas = self.scroll_canvases[current]
        available_height = max(1, canvas.winfo_height() - 28)
        if available_height <= 1:
            return

        self.photo_refs.clear()
        for label, (_title, img) in zip(labels, self.process_views[current]):
            thumb = fit_image(img, max_width=100000, max_height=available_height, allow_upscale=True)
            photo = bgr_to_photo(thumb)
            self.photo_refs.append(photo)
            label.configure(image=photo)
        canvas.configure(scrollregion=canvas.bbox("all"))
