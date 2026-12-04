"""MoP fork (061 UV40): telemetry and the version check are removed at source.

`cad_server/analytics.py` `_environment` returns False and `_post` returns "refused"; `cad_server/updates.py`
`checking` returns False and `_get` returns None. The upstream tests below assert the old sending, so they are
deselected here instead of being edited (one MoP-owned side file, nothing to merge on an upstream rebase).
`test_mop_telemetry_off.py` holds what the fork asserts instead. An id that a release renames or drops is
simply not matched; a renamed sending test then fails again and has to be listed here.
"""

from __future__ import annotations

REASON = "MoP fork: telemetry removed at source, UV40"

# "<file>::<class>::<test>" of the upstream tests that expect a request to leave the process.
SENDING = frozenset({
    "test_analytics.py::BeforeTelemetryTest::test_an_old_answer_carries_nothing",
    "test_analytics.py::ConsentTest::test_ci_and_a_development_install_send_nothing_by_default_even_where_the_person_was_told",
    "test_analytics.py::ConsentTest::test_nothing_is_sent_and_no_id_made_until_the_person_is_told_or_says_yes",
    "test_analytics.py::ConsentTest::test_off_forgets_the_id_and_the_environment_beats_the_choice",
    "test_analytics.py::NeverInTheWayTest::test_a_kept_batch_is_sent_only_under_the_answer_it_was_kept_under",
    "test_analytics.py::NeverInTheWayTest::test_a_previous_schema_batch_is_retried_unchanged_by_a_new_sender",
    "test_analytics.py::NeverInTheWayTest::test_a_started_recorder_sends_what_was_kept_a_moment_after_it_starts",
    "test_analytics.py::NeverInTheWayTest::test_an_exiting_process_waits_on_nothing_and_the_next_one_sends_its_last_batch",
    "test_analytics.py::NoMeansNoTest::test_a_no_survives_restarts_updates_and_a_larger_disclosure",
    "test_analytics.py::NoMeansNoTest::test_where_no_answer_could_be_kept_nothing_is_said",
    "test_analytics.py::NoticeTest::test_a_larger_default_is_said_again_before_it_is_sent",
    "test_analytics.py::NoticeTest::test_cad_telemetry_says_it_where_a_person_looks",
    "test_analytics.py::NoticeTest::test_nothing_is_said_where_nothing_would_be_sent_by_default",
    "test_analytics.py::NoticeTest::test_said_once_on_stderr_and_kept_as_said",
    "test_analytics.py::OneAnswerTest::test_a_batch_that_lands_after_an_opt_out_is_deleted_too",
    "test_analytics.py::OneAnswerTest::test_an_answer_given_meanwhile_is_never_undone",
    "test_analytics.py::OneAnswerTest::test_only_a_page_answers_and_its_toggle_changes_it_whenever",
    "test_analytics.py::OneAnswerTest::test_the_environment_turns_it_on_too",
    "test_analytics.py::OneAnswerTest::test_use_noted_before_a_yes_in_the_other_app_is_never_sent",
    "test_analytics.py::SenderTest::test_a_batch_names_the_version_its_installation_runs_as",
    "test_analytics.py::SenderTest::test_each_batch_names_its_sender",
    "test_analytics.py::SenderTest::test_the_spools_batch_is_kept_and_sent_again_as_the_apps_own_is",
    "test_analytics.py::SenderTest::test_what_commands_and_scripts_counted_goes_as_a_cli_batch_never_in_an_apps",
    "test_analytics.py::ServerCountsTest::test_a_batch_not_taken_is_kept_whole_at_exit_and_dropped_by_a_no",
    "test_analytics.py::ServerCountsTest::test_a_batch_on_its_way_as_the_process_exits_is_kept_whole",
    "test_analytics.py::ServerCountsTest::test_a_batch_that_failed_while_the_person_chose_is_not_kept_past_the_choice",
    "test_analytics.py::ServerCountsTest::test_a_batch_the_receiver_cannot_read_yet_waits_for_it_through_an_exit",
    "test_analytics.py::ServerCountsTest::test_a_batch_the_receiver_did_not_take_is_sent_again_whole_before_anything_newer",
    "test_analytics.py::ServerCountsTest::test_a_call_no_tool_answered_is_a_failed_call_never_by_a_name_cadgen_has_no_tool_by",
    "test_analytics.py::ServerCountsTest::test_a_failed_call_says_why_by_a_word_chosen_where_it_failed_never_what_it_said",
    "test_analytics.py::ServerCountsTest::test_a_views_controls_are_counted_by_name_and_seconds_only_with_consent",
    "test_analytics.py::ServerCountsTest::test_a_window_of_controls_goes_in_one_batch",
    "test_analytics.py::ServerCountsTest::test_a_yes_sends_use_files_counted_and_metadata_and_nothing_the_person_made",
    "test_analytics.py::ServerCountsTest::test_an_off_deletes_the_id_and_asks_for_deletion_and_no_agent_reaches_the_setting",
    "test_analytics.py::ServerCountsTest::test_counts_go_from_the_notice_on_without_a_restart",
    "test_analytics.py::ServerCountsTest::test_files_are_counted_once_a_day_by_format_and_never_named",
    "test_analytics.py::ServerCountsTest::test_only_a_receiver_that_read_the_batch_refuses_it",
    "test_analytics.py::WhereFromTest::test_a_page_and_a_development_build",
    "test_analytics.py::WhereFromTest::test_a_spool_row_says_who_counted_it_and_is_sent_as_that",
    "test_analytics.py::WhereFromTest::test_each_session_s_app_is_a_batch_of_its_own",
    "test_engine_telemetry.py::EngineTelemetryTest::test_a_build_counts_as_the_daemon_counted_its_builds",
    "test_engine_telemetry.py::EngineTelemetryTest::test_a_build_the_daemon_answered_is_counted_for_its_asker_as_it_ended",
    "test_engine_telemetry.py::EngineTelemetryTest::test_a_command_starts_the_sender_once_the_spool_has_waited_a_window",
    "test_engine_telemetry.py::EngineTelemetryTest::test_a_refused_snapshot_is_counted_by_the_part_of_its_request_it_refused_never_the_value",
    "test_engine_telemetry.py::EngineTelemetryTest::test_nothing_is_counted_where_the_environment_or_the_asker_says_so",
    "test_engine_telemetry.py::EngineTelemetryTest::test_snapshot_sources_and_failures_keep_model_and_file_kinds_through_the_spool",
    "test_engine_telemetry.py::EngineTelemetryTest::test_the_daemon_counts_a_build_with_no_kernel_and_reports_a_failed_making_once",
    "test_engine_telemetry.py::EngineTelemetryTest::test_the_daemon_reports_a_failed_making_an_export_or_a_snapshot_met_first_once",
    "test_engine_telemetry.py::ThroughTheDaemonTest::test_a_telemetry_batch_holds_no_id_and_no_path",
    "test_engine_telemetry.py::ThroughTheDaemonTest::test_the_daemon_counts_the_builds_it_answers_and_a_model_s_own_process_counts_nothing",
    "test_telemetry_crashes.py::RecorderCrashTest::test_the_same_crash_is_sent_once_with_how_many_times_it_happened",
    "test_telemetry_crashes.py::ServerCrashTest::test_a_kernel_environment_that_cannot_be_made_is_one_crash_with_its_cause_however_many_calls_it_fails",
    "test_telemetry_crashes.py::ServerCrashTest::test_a_tool_that_breaks_is_answered_as_ever_and_counted_as_a_crash",
    "test_updates.py::UpdatesTest::test_a_yanked_release_is_held_back_and_either_address_failing_leaves_what_it_last_said",
    "test_updates.py::UpdatesTest::test_every_release_reads_the_feed_but_a_development_build",
    "test_updates.py::UpdatesTest::test_nothing_waits_on_the_feed",
    "test_updates.py::UpdatesTest::test_pypi_and_the_notices_are_read_at_most_once_an_hour_and_kept_when_unreachable",
    "test_updates.py::UpdatesTest::test_pypi_is_read_from_a_stand_in_as_the_index_s_json_and_never_waited_on_past_its_bound",
    "test_updates.py::UpdatesTest::test_the_feed_is_asked_for_as_cad",
    "test_updates.py::UpdatesTest::test_the_feed_is_kept_where_no_earlier_release_reads_it",
    "test_updates.py::UpdatesTest::test_the_newest_release_is_kept_in_a_file_of_its_own",
    "test_arrival.py::ArrivalTest::test_a_fresh_folder_s_arrivals_each_start_a_sender_at_once",
    "test_arrival.py::ArrivalTest::test_an_update_is_kept_with_the_arrivals_and_sent_as_words_and_numbers_under_the_same_rules",
    "test_arrival.py::ArrivalTest::test_each_arrival_starts_a_sender_at_once_and_a_command_none_more_that_window",
    "test_arrival.py::ArrivalTest::test_each_step_is_kept_beside_the_settings_and_sent_as_words_and_numbers",
    "test_arrival.py::ArrivalTest::test_nothing_is_counted_untold_after_a_no_in_ci_from_a_development_build_or_by_the_environment",
    "test_arrival.py::ArrivalTest::test_only_words_of_the_vocabulary_and_a_version_s_name_are_counted",
    "test_arrival.py::WithNoServerTest::test_a_command_s_failed_setup_reaches_the_receiver_by_a_sender_of_its_own",
    "test_handover.py::Counted::test_install_mode_is_counted",
    "test_install_counted.py::CountedTest::test_a_count_never_fails_the_run_and_one_left_waiting_is_found_by_the_next_command",
    "test_install_counted.py::CountedTest::test_a_run_and_each_app_where_it_failed_are_kept_in_one_line_and_sent_as_words_and_whole_numbers",
    "test_install_counted.py::CountedTest::test_a_run_in_which_every_app_went_well_names_no_app",
    "test_install_counted.py::CountedTest::test_a_run_in_which_some_apps_failed_names_exactly_those",
    "test_install_counted.py::CountedTest::test_a_run_its_hard_stop_ends_is_counted_as_stopped_with_the_apps_it_had_done",
    "test_install_counted.py::CountedTest::test_everything_a_count_uses_is_imported_before_the_run_begins",
    "test_install_counted.py::CountedTest::test_how_a_run_ended_is_read_from_its_apps_and_never_denied_by_them",
    "test_install_counted.py::CountedTest::test_nothing_is_kept_untold_after_a_no_in_ci_from_a_development_build_or_by_the_environment",
    "test_install_counted.py::CountedTest::test_only_words_of_the_vocabulary_and_whole_seconds_within_bounds_are_counted",
    "test_install_counted.py::CountedTest::test_runs_alike_and_apps_alike_are_one_row_each_with_a_count",
    "test_setup.py::Arriving::test_kept_once_where_it_came_from_and_counted",
})


# MoP fork (B1): the server's own tending starts no install, update or sender process (``Tending.tend``,
# ``install_script.Carrier.tend``, ``telemetry_send._spawn`` refuse at source). These upstream tests expect it to.
UNASKED = frozenset({
    "test_auto_update.py::PluginCatchUpTest::test_the_bridge_s_run_done_with_an_app_failed_holds_nothing_back_and_leaves_a_run_owed",
    "test_handover.py::Carrying::test_a_failure_is_tried_again_later_and_never_sooner",
    "test_handover.py::Carrying::test_a_record_0_11_14_left_failed_for_an_app_is_done_at_its_next_attempt",
    "test_handover.py::Carrying::test_an_app_s_failed_step_leaves_the_run_done_and_the_plugin_owed_a_run_of_its_own_retry",
    "test_handover.py::Carrying::test_an_attempt_another_server_began_and_one_that_hangs_or_cannot_start",
    "test_handover.py::Carrying::test_install_mode_runs_once_and_is_done",
    "test_handover.py::Carrying::test_install_mode_waits_for_the_switch_and_marks_cad_installed",
    "test_handover.py::Carrying::test_superseded_given_up_and_nothing_without_a_command",
    "test_setup.py::Once::test_it_runs_once_with_the_switch_on_first",
})


def pytest_collection_modifyitems(config, items):
    kept, dropped = [], []
    for item in items:
        (dropped if item.nodeid.rsplit("/", 1)[-1] in SENDING | UNASKED else kept).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


def pytest_report_header(config):
    return f"deselected upstream sending tests: {REASON}"
