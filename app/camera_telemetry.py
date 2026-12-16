"""Bound the sender's counters independently of key order and client identity."""
from math import isfinite

_SOURCE = "received selected duplicate early busy expired missed_periods"
_STAGES = "slot_ms draw_ms jpeg_ms buffer_ms transfer_ms send_ms"
_LIFECYCLE = "visible_ms hidden_ms focused_ms blurred_ms visibility_changes focus_changes freezes resumes frozen_ms long_gaps"
_SECTIONS = {
    "scheduler": "ticks initial_capture_requests skipped_capture_busy skipped_socket_unavailable "
                 "capture_started stats_send_errors capture_in_progress",
    "capture": "capture_calls skipped_no_video skipped_video_not_ready skipped_source_changed "
               "skipped_socket_before_encode skipped_socket_after_encode skipped_queue_before_encode "
               "skipped_queue_after_encode skipped_aborted encode_attempts encode_completed encode_errors "
               "jpeg_empty jpeg_encoded jpeg_bytes_total jpeg_bytes_last jpeg_bytes_max encode_ms_total "
               "encode_ms_max frames_sent bytes_sent buffered_amount_max video_frame_callback_supported "
               "video_frame_callbacks video_frames_presented video_first_frame_at_ms video_last_frame_at_ms "
               "video_observation_ms video_fps video_last_frame_age_ms",
    "latency": "response_age_ms send_to_result_ms render_age_ms responses_received discarded_by_age frames_without_response pending_results expired_results "
               "late_responses fresh_renders first_fresh_visible_ms first_fresh_focus_ms first_fresh_resume_ms",
    "source": _SOURCE + " media_ms stale_jpeg reader_stalls timestamp_stalls encode_stalls receiver_stalls "
                        "restarts worker_errors slow_windows play_errors fallback worker window_processor worker_starts "
                        "live muted paused encoding read_age_ms progress_age_ms",
    "stages": _STAGES,
    "lifecycle": _LIFECYCLE + " visible focused frozen reconnects run_freezes run_resumes run_frozen_ms",
    "window": f"{_SOURCE} {_STAGES} {_LIFECYCLE} duration_ms expected sent responses late rendered before_queue after_queue "
              "response_age_ms send_to_result_ms render_age_ms discarded_by_age stale_jpeg encode_errors",
}


def _numbers(value, fields):
    if not isinstance(value, dict):
        return {}
    result = {}
    for key in fields.split():
        if key in value:
            number = value[key]
            if (number is None or isinstance(number, bool)
                    or (type(number) in (float, int) and 0 <= number <= 1e16 and isfinite(number))):
                result[key] = number
    return result


def sender_stats(payload: dict) -> dict:
    browser = _numbers(payload, "schema_version report_seq uptime_ms selected_fps final_window")
    for section, fields in _SECTIONS.items():
        if section in payload or section in ("scheduler", "capture", "latency"):
            browser[section] = _numbers(payload.get(section), fields)
    latency = payload.get("latency", {})
    if isinstance(latency, dict):
        for key in ("result", "overlay", "transport"):
            if key in latency or key != "transport":
                browser["latency"][key] = _numbers(latency.get(key), "samples p50_ms p95_ms p99_ms")
    return browser
