from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class SlopeInfo:
    start_index: int = 0
    end_index: int = 0
    center_index: int = 0
    center_value: float = 0.0
    delta: float = 0.0
    is_rise: bool = False

    def __str__(self) -> str:
        direction = "RISE" if self.is_rise else "FALL"
        return f"[{self.start_index}~{self.end_index}] {direction} Center={self.center_index}, Delta={self.delta}"


@dataclass
class PeakInfo:
    start_index: int = 0
    peak_index: int = 0
    end_index: int = 0
    value: float = 0.0

    def __str__(self) -> str:
        return f"[{self.start_index}~{self.end_index}] Peak={self.peak_index}, Value={self.value}"


@dataclass
class ScanResult:
    rises: list[SlopeInfo] = field(default_factory=list)
    falls: list[SlopeInfo] = field(default_factory=list)


@dataclass
class _PeakGroup:
    min_index: int = 2**31 - 1
    max_index: int = -(2**31)
    items: list[PeakInfo] = field(default_factory=list)

    def add_peak(self, peak: PeakInfo) -> None:
        self.items.append(peak)
        self.min_index = min(self.min_index, peak.peak_index)
        self.max_index = max(self.max_index, peak.peak_index)

    def add_group(self, group: _PeakGroup) -> None:
        self.min_index = min(self.min_index, group.min_index)
        self.max_index = max(self.max_index, group.max_index)
        self.items.extend(group.items)


class BrightRatioAnalyzer:
    @staticmethod
    def merge_slopes(items: list[SlopeInfo] | None) -> list[SlopeInfo]:
        if items is None or len(items) <= 1:
            return items or []

        ordered = sorted(items, key=lambda item: item.start_index)
        merged: list[SlopeInfo] = []
        current = ordered[0]

        for next_item in ordered[1:]:
            if next_item.start_index <= current.end_index:
                start_index = min(current.start_index, next_item.start_index)
                end_index = max(current.end_index, next_item.end_index)
                current = SlopeInfo(
                    start_index=start_index,
                    end_index=end_index,
                    center_index=(start_index + end_index) // 2,
                    center_value=(current.center_value + next_item.center_value) / 2,
                    delta=max(current.delta, next_item.delta),
                    is_rise=current.is_rise,
                )
            else:
                merged.append(current)
                current = next_item

        merged.append(current)
        return merged

    @staticmethod
    def find_rises_and_falls(
        ratio: Iterable[float] | None,
        ths_w: int = 4,
        threshold: float = 0.05,
        debug: bool = False,
    ) -> ScanResult:
        values = list(ratio) if ratio is not None else []
        result = ScanResult()

        if len(values) <= ths_w or ths_w <= 0:
            return result

        max_item = max(values)
        delta_threshold = max_item * threshold

        for i in range(ths_w, len(values)):
            delta = values[i] - values[i - ths_w]
            center = i - ths_w // 2

            if delta > delta_threshold:
                result.rises.append(
                    SlopeInfo(
                        start_index=i - ths_w,
                        end_index=i,
                        center_index=center,
                        center_value=values[center],
                        delta=delta,
                        is_rise=True,
                    )
                )
                if debug:
                    print(f"RISE [{i - ths_w}~{i}] center={center}, delta={delta}")
            elif -delta > delta_threshold:
                result.falls.append(
                    SlopeInfo(
                        start_index=i - ths_w,
                        end_index=i,
                        center_index=center,
                        center_value=values[center],
                        delta=-delta,
                        is_rise=False,
                    )
                )
                if debug:
                    print(f"FALL [{i - ths_w}~{i}] center={center}, delta={-delta}")

        result.rises = BrightRatioAnalyzer.merge_slopes(result.rises)
        result.falls = BrightRatioAnalyzer.merge_slopes(result.falls)
        return result

    @staticmethod
    def find_peaks(
        data: Iterable[float] | None,
        rises: list[SlopeInfo] | None,
        falls: list[SlopeInfo] | None,
        max_peak_center_width: int = 11,
    ) -> list[PeakInfo]:
        values = list(data) if data is not None else []
        peaks: list[PeakInfo] = []

        if not values or rises is None or falls is None:
            return peaks

        for rise in rises:
            matched_fall = next(
                (
                    fall
                    for fall in falls
                    if fall.center_index > rise.center_index
                    and (fall.center_index - rise.center_index) <= max_peak_center_width
                ),
                None,
            )
            if matched_fall is None:
                continue

            seg_start = min(rise.center_index, matched_fall.center_index)
            seg_end = max(rise.center_index, matched_fall.center_index)

            max_value = values[seg_start]
            max_start = seg_start
            max_end = seg_start

            for i in range(seg_start + 1, seg_end + 1):
                if values[i] > max_value:
                    max_value = values[i]
                    max_start = i
                    max_end = i
                elif values[i] == max_value:
                    max_end = i

            peaks.append(
                PeakInfo(
                    start_index=rise.center_index,
                    peak_index=(max_start + max_end) // 2,
                    end_index=matched_fall.center_index,
                    value=max_value,
                )
            )

        return BrightRatioAnalyzer.merge_overlapped_peaks(peaks)

    @staticmethod
    def get_peak_by_high_value(
        data: Iterable[float] | None,
        rises: list[SlopeInfo] | None,
        falls: list[SlopeInfo] | None,
        max_center_gap: int = 11,
        top_n: int = 10,
    ) -> list[PeakInfo]:
        peaks = BrightRatioAnalyzer.find_peaks(data, rises, falls, max_center_gap)
        top = sorted(peaks, key=lambda peak: peak.value, reverse=True)[:top_n]
        return sorted(top, key=lambda peak: peak.peak_index)

    @staticmethod
    def get_peak_by_group(
        data: Iterable[float] | None,
        rises: list[SlopeInfo] | None,
        falls: list[SlopeInfo] | None,
        max_peak_center_width: int = 11,
        group_gab_min: int = 30,
        group_gab_max: int = 60,
        group_peak_count: int = 10,
        group_count: int = 2,
    ) -> list[PeakInfo]:
        groups: list[_PeakGroup] = []

        peaks = BrightRatioAnalyzer.find_peaks(data, rises, falls, max_peak_center_width)
        peaks = sorted(peaks, key=lambda peak: peak.value, reverse=True)

        for peak in peaks:
            target_group: _PeakGroup | None = None
            for group in groups:
                if group.min_index - group_gab_max < peak.peak_index < group.max_index + group_gab_max:
                    target_group = group
                    break

            if target_group is None:
                target_group = _PeakGroup()
                groups.append(target_group)

            target_group.add_peak(peak)

            for i in range(len(groups) - 2, -1, -1):
                group = groups[i + 1]
                for other in groups:
                    if other is group:
                        continue
                    if (
                        group.max_index < other.min_index
                        and other.min_index - group_gab_max < group.max_index
                    ) or (
                        other.max_index < group.min_index
                        and group.min_index < other.max_index + group_gab_max
                    ):
                        groups.pop(i + 1)
                        other.add_group(group)
                        break

            full_groups: list[_PeakGroup] = []
            for group in groups:
                if group_peak_count <= len(group.items):
                    full_groups.append(group)
                    if len(full_groups) == group_count:
                        ret: list[PeakInfo] = []
                        for full_group in full_groups:
                            ret.extend(full_group.items)
                        return sorted(ret, key=lambda item: item.peak_index)

        return []




    def get_peak_by_start_point_group(
            data: Iterable[float] | None,
            rises: list[SlopeInfo] | None,
            falls: list[SlopeInfo] | None,
            start_point: int,
            pre_peaks: int,
            post_peaks: int,
            max_peak_center_width: int = 11,
            expected_interval: int = 24,  # 추가: 예상 ball 간격 (pixel)
            interval_tolerance: float = 0.2,  # 추가: 간격 허용 오차 (default 20%)
    ) -> list[PeakInfo]:
        peaks = BrightRatioAnalyzer.find_peaks(data, rises, falls, max_peak_center_width)
        if not peaks:
            return []

        # value 높은 순으로 정렬 → 한 줄씩 추가하며 grouping 시도
        sorted_by_value = sorted(peaks, key=lambda p: p.value, reverse=True)

        min_interval = expected_interval * (1 - interval_tolerance)
        max_interval = expected_interval * (1 + interval_tolerance)

        def is_valid_group(candidates: list[PeakInfo]) -> tuple[list[PeakInfo], list[PeakInfo]]:
            """
            candidates를 start_point 기준 앞/뒤로 분리하고,
            간격 조건을 만족하는 peak만 선택하여 반환
            """
            ordered = sorted(candidates, key=lambda p: p.peak_index)
            front = [p for p in ordered if p.peak_index <= start_point]
            back = [p for p in ordered if p.peak_index > start_point]

            def filter_by_interval(group: list[PeakInfo], reverse: bool) -> list[PeakInfo]:
                """
                start_point에서 가까운 순으로 간격 검증하며 유효한 peak만 선택
                reverse=True: front (start_point에서 멀어지는 방향이 역순)
                """
                if not group:
                    return []

                # start_point에 가까운 순으로 처리
                ordered_group = list(reversed(group)) if reverse else group
                valid = []

                for i, peak in enumerate(ordered_group):
                    if i == 0:
                        valid.append(peak)
                        continue

                    prev = valid[-1]
                    interval = abs(peak.peak_index - prev.peak_index)
                    if min_interval <= interval <= max_interval:
                        valid.append(peak)
                    # 간격이 너무 좁으면 노이즈 → 스킵
                    # 간격이 너무 넓으면 다른 group → 중단
                    elif interval > max_interval:
                        break

                return list(reversed(valid)) if reverse else valid

            valid_front = filter_by_interval(front, reverse=True)
            valid_back = filter_by_interval(back, reverse=False)

            return valid_front, valid_back

        best_front: list[PeakInfo] = []
        best_back: list[PeakInfo] = []

        for i in range(1, len(sorted_by_value) + 1):
            candidates = sorted_by_value[:i]
            valid_front, valid_back = is_valid_group(candidates)

            # 더 많이 채워진 결과를 best로 갱신
            if len(valid_front) + len(valid_back) >= len(best_front) + len(best_back):
                best_front = valid_front
                best_back = valid_back

            # pre/post 모두 충족하면 조기 종료
            if len(valid_front) >= pre_peaks and len(valid_back) >= post_peaks:
                break

        selected_front = best_front[-pre_peaks:] if pre_peaks > 0 else []
        selected_back = best_back[:post_peaks] if post_peaks > 0 else []

        return selected_front + selected_back


    @staticmethod
    def get_peak_by_start_point_group_old(
        data: Iterable[float] | None,
        rises: list[SlopeInfo] | None,
        falls: list[SlopeInfo] | None,
        start_point: int,
        pre_peaks: int,
        post_peaks: int,
        max_peak_center_width: int = 11,
    ) -> list[PeakInfo]:
        peaks = BrightRatioAnalyzer.find_peaks(data, rises, falls, max_peak_center_width)
        if not peaks:
            return []

        max_peak_value = max(peak.value for peak in peaks)
        min_peak_value = max_peak_value * 0.80
        filtered_peaks = [peak for peak in peaks if peak.value >= min_peak_value]
        if not filtered_peaks:
            return []

        ordered = sorted(filtered_peaks, key=lambda peak: peak.peak_index)
        front = [peak for peak in ordered if peak.peak_index <= start_point]
        back = [peak for peak in ordered if start_point < peak.peak_index]

        selected_front = front[-max(0, pre_peaks) :] if pre_peaks > 0 else []
        selected_back = back[: max(0, post_peaks)] if post_peaks > 0 else []
        return selected_front + selected_back

    @staticmethod
    def filter_slopes(
        target: list[SlopeInfo],
        rate: float = 0.2,
        idx_min: int = -(2**31),
        idx_max: int = 2**31 - 1,
    ) -> list[SlopeInfo]:
        ret: list[SlopeInfo] = []
        max_value = max(abs(item.center_value) for item in target)
        try:
            filtered = [item for item in target if idx_min < item.start_index and item.end_index < idx_max]
            while 0.1 < rate:
                threshold = max_value * rate
                ret = [item for item in filtered if abs(item.delta) > threshold]
                if ret:
                    break
                rate -= 0.01
                print(f"[Filter] rate={rate:.2f}  threshold={threshold:.4f}  count={len(ret)}")
        except Exception as exc:
            print(str(exc))

        return ret

    @staticmethod
    def merge_overlapped_peaks(peaks: list[PeakInfo]) -> list[PeakInfo]:
        if len(peaks) <= 1:
            return peaks

        ordered = sorted(peaks, key=lambda peak: peak.start_index)
        merged: list[PeakInfo] = []
        current = ordered[0]

        for next_peak in ordered[1:]:
            if next_peak.start_index <= current.end_index:
                current = PeakInfo(
                    start_index=min(current.start_index, next_peak.start_index),
                    end_index=max(current.end_index, next_peak.end_index),
                    peak_index=current.peak_index if current.value >= next_peak.value else next_peak.peak_index,
                    value=max(current.value, next_peak.value),
                )
            else:
                merged.append(current)
                current = next_peak

        merged.append(current)
        return merged

    @staticmethod
    def MergeSlopes(items: list[SlopeInfo] | None) -> list[SlopeInfo]:
        return BrightRatioAnalyzer.merge_slopes(items)

    @staticmethod
    def FindRisesAndFalls(
        ratio: Iterable[float] | None,
        ths_w: int = 4,
        threshold: float = 0.05,
        debug: bool = False,
    ) -> ScanResult:
        return BrightRatioAnalyzer.find_rises_and_falls(ratio, ths_w, threshold, debug)

    @staticmethod
    def FindPeaks(
        data: Iterable[float] | None,
        rises: list[SlopeInfo] | None,
        falls: list[SlopeInfo] | None,
        maxPeakCenterWidth: int = 11,
    ) -> list[PeakInfo]:
        return BrightRatioAnalyzer.find_peaks(data, rises, falls, maxPeakCenterWidth)

    @staticmethod
    def GetPeakByHIghValue(
        data: Iterable[float] | None,
        rises: list[SlopeInfo] | None,
        falls: list[SlopeInfo] | None,
        maxCenterGap: int = 11,
        topN: int = 10,
    ) -> list[PeakInfo]:
        return BrightRatioAnalyzer.get_peak_by_high_value(data, rises, falls, maxCenterGap, topN)

    @staticmethod
    def GetPeakByGroup(
        data: Iterable[float] | None,
        rises: list[SlopeInfo] | None,
        falls: list[SlopeInfo] | None,
        maxPeakCenterWidth: int = 11,
        group_gab_min: int = 30,
        group_gab_max: int = 60,
        group_peak_count: int = 10,
        group_count: int = 2,
    ) -> list[PeakInfo]:
        return BrightRatioAnalyzer.get_peak_by_group(
            data,
            rises,
            falls,
            maxPeakCenterWidth,
            group_gab_min,
            group_gab_max,
            group_peak_count,
            group_count,
        )

    @staticmethod
    def GetPeakByStartPointGroup(
        data: Iterable[float] | None,
        rises: list[SlopeInfo] | None,
        falls: list[SlopeInfo] | None,
        startPoint: int,
        prePeaks: int,
        postPeaks: int,
        maxPeakCenterWidth: int = 11,
    ) -> list[PeakInfo]:
        return BrightRatioAnalyzer.get_peak_by_start_point_group(
            data,
            rises,
            falls,
            startPoint,
            prePeaks,
            postPeaks,
            maxPeakCenterWidth,
        )

    @staticmethod
    def Filter(
        target: list[SlopeInfo],
        rate: float = 0.2,
        idx_min: int = -(2**31),
        idx_max: int = 2**31 - 1,
    ) -> list[SlopeInfo]:
        return BrightRatioAnalyzer.filter_slopes(target, rate, idx_min, idx_max)


def main() -> None:
    data = [
        0.10, 0.11, 0.12, 0.15, 0.42, 0.78, 0.83, 0.49, 0.18, 0.14,
        0.11, 0.13, 0.16, 0.40, 0.74, 0.80, 0.43, 0.17, 0.12, 0.10,
        0.11, 0.14, 0.19, 0.44, 0.79, 0.85, 0.47, 0.20, 0.13, 0.11,
        0.10, 0.12, 0.18, 0.41, 0.76, 0.82, 0.45, 0.16, 0.12, 0.10,
        0.10, 0.11, 0.12, 0.15, 0.42, 0.78, 0.83, 0.49, 0.18, 0.14,
        0.11, 0.13, 0.16, 0.40, 0.74, 0.80, 0.43, 0.17, 0.12, 0.10,
        0.11, 0.14, 0.19, 0.44, 0.79, 0.85, 0.47, 0.20, 0.13, 0.11,
        0.10, 0.12, 0.18, 0.41, 0.76, 0.82, 0.45, 0.16, 0.12, 0.10,
    ]
    start_point = len(data) // 2
    pre_peaks = 2
    post_peaks = 2
    max_peak_center_width = 6

    scan = BrightRatioAnalyzer.find_rises_and_falls(data, ths_w=2, threshold=0.2)
    peaks = BrightRatioAnalyzer.find_peaks(data, scan.rises, scan.falls, max_peak_center_width)
    selected = BrightRatioAnalyzer.get_peak_by_start_point_group(
        data,
        scan.rises,
        scan.falls,
        start_point,
        pre_peaks,
        post_peaks,
        max_peak_center_width,
    )

    print("=== Bright Ratio Analyzer Test ===")
    print(f"start_point={start_point}, pre_peaks={pre_peaks}, post_peaks={post_peaks}")
    print(f"rise_count={len(scan.rises)}, fall_count={len(scan.falls)}, peak_count={len(peaks)}")
    print("\n[All Peaks]")
    for peak in peaks:
        print(f"  {peak}")

    print("\n[Selected Peaks]")
    for peak in selected:
        print(f"  {peak}")


if __name__ == "__main__":
    main()
