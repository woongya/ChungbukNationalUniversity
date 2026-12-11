from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import cv2
from cv2.typing import MatLike

from gui_utils import bgr_to_photo


ImageArray = MatLike


class ImageCanvas(ttk.Frame):
    def __init__(self, parent: tk.Widget) -> None:
        super().__init__(parent)
        self.image_bgr: ImageArray | None = None
        self.photo: tk.PhotoImage | None = None
        self.zoom = 1.0

        toolbar = ttk.Frame(self)
        toolbar.pack(fill=tk.X, padx=4, pady=4)
        ttk.Button(toolbar, text="Zoom +", command=self.zoom_in).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(toolbar, text="Zoom -", command=self.zoom_out).pack(side=tk.LEFT)

        body = ttk.Frame(self)
        body.pack(fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(body, bg="#111827", highlightthickness=0)
        xbar = ttk.Scrollbar(body, orient=tk.HORIZONTAL, command=self.canvas.xview)
        ybar = ttk.Scrollbar(body, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=xbar.set, yscrollcommand=ybar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)

    def set_image(self, image_bgr: ImageArray, reset_zoom: bool = True) -> None:
        self.image_bgr = image_bgr
        if reset_zoom:
            self.zoom = 1.0
        self.render()

    def render(self) -> None:
        if self.image_bgr is None:
            return
        h, w = self.image_bgr.shape[:2]
        target = cv2.resize(self.image_bgr, (max(1, int(w * self.zoom)), max(1, int(h * self.zoom))))
        self.photo = bgr_to_photo(target)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
        self.canvas.configure(scrollregion=(0, 0, target.shape[1], target.shape[0]))

    def zoom_in(self) -> None:
        self.zoom = min(5.0, self.zoom * 1.25)
        self.render()

    def zoom_out(self) -> None:
        self.zoom = max(0.1, self.zoom / 1.25)
        self.render()

    def center_on(self, x: float, y: float) -> None:
        if self.image_bgr is None:
            return
        h, w = self.image_bgr.shape[:2]
        zw = max(1.0, w * self.zoom)
        zh = max(1.0, h * self.zoom)
        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        left = (x * self.zoom - canvas_w / 2) / zw
        top = (y * self.zoom - canvas_h / 2) / zh
        self.canvas.xview_moveto(min(max(left, 0.0), 1.0))
        self.canvas.yview_moveto(min(max(top, 0.0), 1.0))
