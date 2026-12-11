from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

import cv2
from cv2.typing import MatLike

from gui_utils import bgr_to_photo, fit_image


ImageArray = MatLike


class TrainingDataTab(ttk.Frame):
    def __init__(
        self,
        parent: tk.Widget,
        on_load_candidates: Callable[[], None],
        on_select_candidate: Callable[[int], None],
        on_label_candidate: Callable[[str], None],
        on_train_model: Callable[[str], None],
    ) -> None:
        super().__init__(parent)
        self.on_load_candidates = on_load_candidates
        self.on_select_candidate = on_select_candidate
        self.on_label_candidate = on_label_candidate
        self.on_train_model = on_train_model
        self.preview_photo: tk.PhotoImage | None = None
        self.preview_image: ImageArray | None = None
        self.preview_guide_center: tuple[int, int] | None = None
        self.preview_guide_radius: int | None = None
        self._updating_label_var = False

        self.status_var = tk.StringVar(value="학습 샘플 후보가 없습니다.")
        self.detail_var = tk.StringVar(value="분석 후 후보를 불러오면 Ball 상세가 표시됩니다.")
        self.model_var = tk.StringVar(value="rf")
        self.show_ball_guide_var = tk.BooleanVar(value=True)
        self.label_var = tk.StringVar(value="")

        top_bar = ttk.Frame(self, style="Panel.TFrame")
        top_bar.pack(fill=tk.X, padx=8, pady=(8, 4))
        ttk.Label(top_bar, text="학습 데이터 후보", style="Header.TLabel").pack(side=tk.LEFT)

        action_bar = ttk.Frame(top_bar, style="Panel.TFrame")
        action_bar.pack(side=tk.RIGHT)
        ttk.Button(action_bar, text="후보 불러오기", command=self.on_load_candidates).pack(side=tk.LEFT)
        ttk.Label(action_bar, text="모델", padding=(10, 0, 4, 0)).pack(side=tk.LEFT)
        model_combo = ttk.Combobox(
            action_bar,
            textvariable=self.model_var,
            state="readonly",
            width=8,
            values=("rf", "lr"),
        )
        model_combo.pack(side=tk.LEFT)
        ttk.Button(
            action_bar,
            text="학습 실행",
            command=lambda: self.on_train_model(self.model_var.get()),
        ).pack(side=tk.LEFT, padx=(6, 0))

        ttk.Label(self, textvariable=self.status_var, justify=tk.LEFT, wraplength=900).pack(
            anchor=tk.W,
            fill=tk.X,
            padx=8,
            pady=(0, 8),
        )

        split = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        split.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        left = ttk.Frame(split, style="Panel.TFrame", width=360)
        right = ttk.Frame(split, style="Panel.TFrame")
        split.add(left, weight=1)
        split.add(right, weight=3)

        list_frame = ttk.Frame(left, style="Panel.TFrame")
        list_frame.pack(fill=tk.BOTH, expand=True)
        self.listbox = tk.Listbox(list_frame, font=("Malgun Gothic", 10), activestyle="dotbox", exportselection=False)
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scrollbar.set)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.listbox.bind("<<ListboxSelect>>", self._handle_select)

        detail_frame = ttk.Frame(left, style="Panel.TFrame")
        detail_frame.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(detail_frame, textvariable=self.detail_var, justify=tk.LEFT, wraplength=320).pack(
            anchor=tk.W,
            fill=tk.X,
        )

        label_frame = ttk.LabelFrame(left, text="학습 라벨", padding=8)
        label_frame.pack(fill=tk.X, pady=(10, 0))
        ttk.Radiobutton(
            label_frame,
            text="양품",
            value="good",
            variable=self.label_var,
            command=self._handle_label_change,
        ).pack(anchor=tk.W)
        ttk.Radiobutton(
            label_frame,
            text="불량",
            value="defect",
            variable=self.label_var,
            command=self._handle_label_change,
        ).pack(anchor=tk.W, pady=(4, 0))
        ttk.Radiobutton(
            label_frame,
            text="보류",
            value="hold",
            variable=self.label_var,
            command=self._handle_label_change,
        ).pack(anchor=tk.W, pady=(4, 0))

        preview_header = ttk.Frame(right, style="Panel.TFrame")
        preview_header.pack(fill=tk.X, padx=8, pady=(8, 4))
        ttk.Label(preview_header, text="Ball ROI 미리보기", style="Header.TLabel").pack(side=tk.LEFT)
        ttk.Checkbutton(
            preview_header,
            text="기준 원",
            variable=self.show_ball_guide_var,
            command=self.refresh_preview,
        ).pack(side=tk.RIGHT)

        preview_card = ttk.Frame(right, style="Panel.TFrame")
        preview_card.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))
        self.preview_label = ttk.Label(preview_card, anchor=tk.CENTER)
        self.preview_label.pack(fill=tk.BOTH, expand=True)

    def set_status(self, text: str) -> None:
        self.status_var.set(text)

    def set_candidates(self, labels: list[str]) -> None:
        self.listbox.delete(0, tk.END)
        for label in labels:
            self.listbox.insert(tk.END, label)

    def select_index(self, index: int) -> None:
        if self.listbox.size() <= 0 or index < 0 or index >= self.listbox.size():
            return
        self.listbox.selection_clear(0, tk.END)
        self.listbox.selection_set(index)
        self.listbox.activate(index)
        self.listbox.see(index)

    def set_selected_label(self, label: str) -> None:
        self._updating_label_var = True
        self.label_var.set(label)
        self._updating_label_var = False

    def set_detail(
        self,
        text: str,
        preview: ImageArray | None,
        guide_center: tuple[int, int] | None = None,
        guide_radius: int | None = None,
    ) -> None:
        self.detail_var.set(text)
        self.preview_image = preview.copy() if preview is not None else None
        self.preview_guide_center = guide_center
        self.preview_guide_radius = guide_radius
        self.refresh_preview()

    def refresh_preview(self) -> None:
        if self.preview_image is None:
            self.preview_photo = None
            self.preview_label.configure(image="")
            return

        preview = self.preview_image.copy()
        if self.show_ball_guide_var.get() and self.preview_guide_center is not None and self.preview_guide_radius is not None:
            cv2.circle(
                preview,
                (int(self.preview_guide_center[0]), int(self.preview_guide_center[1])),
                int(self.preview_guide_radius),
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        thumb = fit_image(preview, max_width=560, max_height=560, allow_upscale=True)
        self.preview_photo = bgr_to_photo(thumb)
        self.preview_label.configure(image=self.preview_photo)

    def clear(self) -> None:
        self.set_candidates([])
        self.set_status("학습 샘플 후보가 없습니다.")
        self.set_selected_label("")
        self.set_detail("분석 후 후보를 불러오면 Ball 상세가 표시됩니다.", None)

    def _handle_select(self, _event: tk.Event) -> None:
        selected = self.listbox.curselection()
        if not selected:
            return
        self.on_select_candidate(int(selected[0]))

    def _handle_label_change(self) -> None:
        if self._updating_label_var:
            return
        label = self.label_var.get().strip()
        if not label:
            return
        self.on_label_candidate(label)
