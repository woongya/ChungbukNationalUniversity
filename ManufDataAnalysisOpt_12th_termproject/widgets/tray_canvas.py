from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

import pandas as pd

from tray_ball_analysis_pipeline import Config
from gui_utils import grade_color


class TrayCanvas(ttk.Frame):
    def __init__(
        self,
        parent: tk.Widget,
        config: Config,
        on_chip_click: Callable[[int, int], None],
        on_chip_double_click: Callable[[int, int], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.on_chip_click = on_chip_click
        self.on_chip_double_click = on_chip_double_click
        self.chip_df: pd.DataFrame = pd.DataFrame()
        self.canvas = tk.Canvas(self, bg="#f8fafc", highlightthickness=1, highlightbackground="#cbd5e1")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.canvas.bind("<Configure>", lambda _event: self.draw())
        self.canvas.bind("<Button-1>", self.handle_click)
        self.canvas.bind("<Double-Button-1>", self.handle_double_click)
        self.selected_chip_row: int | None = None  # Added
        self.selected_chip_col: int | None = None  # Added

    def set_chip_data(self, chip_df: pd.DataFrame) -> None:
        self.chip_df = chip_df.copy()
        self.draw()

    def set_selected_chip(self, row: int | None, col: int | None) -> None:  # Added
        self.selected_chip_row = row
        self.selected_chip_col = col
        self.draw()

    def draw(self) -> None:
        self.canvas.delete("all")
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        pad = 20
        grid_w = width - pad * 2
        grid_h = height - pad * 2
        cell_w = grid_w / self.config.chip_cols
        cell_h = grid_h / self.config.chip_rows
        self.canvas.create_rectangle(pad, pad, width - pad, height - pad, outline="#334155", width=2)

        chip_lookup = {}
        if not self.chip_df.empty:
            for _, chip_row_data in self.chip_df.iterrows():
                chip_lookup[(int(chip_row_data["chip_row"]), int(chip_row_data["chip_col"]))] = chip_row_data

        for r in range(self.config.chip_rows):
            for c in range(self.config.chip_cols):
                x1 = pad + c * cell_w
                y1 = pad + r * cell_h
                x2 = x1 + cell_w
                y2 = y1 + cell_h
                row_data = chip_lookup.get((r, c)) # Renamed 'row' to 'row_data' to avoid conflict
                grade = row_data["pred_grade"] if row_data is not None else "N"
                fill = grade_color(str(grade))
                reinspect_selected = bool(int(row_data.get("reinspect_selected", 0))) if row_data is not None else False
                selection_rank = int(row_data.get("selection_rank", 0)) if row_data is not None else 0
                
                outline_color = "#475569"
                outline_width = 1
                if reinspect_selected:
                    outline_color = "#2563eb"
                    outline_width = 2
                if r == self.selected_chip_row and c == self.selected_chip_col: # Added highlight logic
                    outline_color = "red"
                    outline_width = 3

                self.canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline=outline_color, width=outline_width)
                self.canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=str(grade), font=("Malgun Gothic", 8, "bold"))
                if reinspect_selected:
                    self.canvas.create_text(
                        x2 - 6,
                        y1 + 6,
                        text=str(selection_rank if selection_rank > 0 else ""),
                        anchor="ne",
                        font=("Malgun Gothic", 8, "bold"),
                        fill="#1d4ed8",
                    )

    def handle_click(self, event: tk.Event) -> None:
        row, col = self._event_to_chip(event)
        if row is None or col is None:
            return
        self.set_selected_chip(row, col) # Update selected chip and redraw
        self.on_chip_click(row, col)

    def handle_double_click(self, event: tk.Event) -> None:
        row, col = self._event_to_chip(event)
        if row is None or col is None:
            return
        self.set_selected_chip(row, col)
        if self.on_chip_double_click is not None:
            self.on_chip_double_click(row, col)

    def _event_to_chip(self, event: tk.Event) -> tuple[int | None, int | None]:
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        pad = 20
        grid_w = width - pad * 2
        grid_h = height - pad * 2
        if not (pad <= event.x <= width - pad and pad <= event.y <= height - pad):
            return None, None
        col = int((event.x - pad) / (grid_w / self.config.chip_cols))
        row = int((event.y - pad) / (grid_h / self.config.chip_rows))
        return row, col
