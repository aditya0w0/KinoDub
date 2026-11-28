import 'package:file_picker/file_picker.dart';
import 'package:flutter/cupertino.dart';
import 'package:flutter/services.dart';
import '../core/theme/hig_colors.dart';
import '../core/theme/hig_typography.dart';
import '../core/widgets/hig_components.dart';
import '../models/pipe_models.dart';
import '../models/pipe_preferences.dart';
import '../services/bilibili_parser.dart';
import '../widgets/job_settings_sheet.dart';
import '../widgets/video_job_card.dart';
import 'home_shell.dart';

enum _QueueFilter { all, active, review, done }

class StudioScreen extends StatefulWidget {
  final PipePreferences prefs;
  final DashboardSnapshot? dashboard;
  final List<JobRecord> jobs;
  final String? activeJobLatestLog;
  final bool loading;
  final bool uploadingLocal;
  final bool togglingWorker;
  final String? connectionError;
  final ShareBannerState? shareBanner;
  final ParsedBilibiliShare? clipboardSuggestion;
  final AppUpdateState updateState;
  final String Function(String jobId) thumbnailUrlFor;

  final VoidCallback onOpenUpdateSettings;
  final VoidCallback onDownloadUpdate;
  final VoidCallback onDismissBanner;
  final VoidCallback onDismissClipboard;
  final VoidCallback onQueueClipboard;
  final Future<void> Function(PipePreferences next) onSavePrefs;
  final Future<void> Function(JobRecord job, JobSettingsResult settings)
      onApplyJobSettings;
  final Future<void> Function(List<String> filePaths) onUploadLocalFiles;
  final Future<void> Function(bool start) onToggleWorker;
  final Future<void> Function() onRefresh;
  final void Function(
    String rawText, {
    SharePipelineMode? mode,
    String? targetLanguage,
  }) onSubmitUrl;
  final Future<void> Function(
    List<String> urls, {
    SharePipelineMode? mode,
    String? targetLanguage,
  }) onSubmitBatch;
  final ValueChanged<JobRecord> onOpenJob;
  final ValueChanged<JobRecord> onOpenEditor;
  final Future<void> Function(String jobId) onCancelJob;
  final Future<void> Function(String jobId) onRetryJob;
  final Future<void> Function(String jobId) onDeleteJob;
  final Future<void> Function([String? path]) onOpenWebUi;
  final VoidCallback onOpenAccount;
  final VoidCallback onOpenSettings;

  const StudioScreen({
    super.key,
    required this.prefs,
    required this.dashboard,
    required this.jobs,
    required this.activeJobLatestLog,
    required this.loading,
    required this.uploadingLocal,
    required this.togglingWorker,
    required this.connectionError,
    required this.shareBanner,
    required this.clipboardSuggestion,
    required this.updateState,
    required this.thumbnailUrlFor,
    required this.onOpenUpdateSettings,
    required this.onDownloadUpdate,
    required this.onDismissBanner,
    required this.onDismissClipboard,
    required this.onQueueClipboard,
    required this.onSavePrefs,
    required this.onApplyJobSettings,
    required this.onUploadLocalFiles,
    required this.onToggleWorker,
    required this.onRefresh,
    required this.onSubmitUrl,
    required this.onSubmitBatch,
    required this.onOpenJob,
    required this.onOpenEditor,
    required this.onCancelJob,
    required this.onRetryJob,
    required this.onDeleteJob,
    required this.onOpenWebUi,
    required this.onOpenAccount,
    required this.onOpenSettings,
  });

  @override
  State<StudioScreen> createState() => _StudioScreenState();
}

class _StudioScreenState extends State<StudioScreen> {
  final TextEditingController _urlController = TextEditingController();
  _QueueFilter _filter = _QueueFilter.all;

  @override
  void dispose() {
    _urlController.dispose();
    super.dispose();
  }

  Future<void> _pasteFromClipboard() async {
    HapticFeedback.selectionClick();
    final data = await Clipboard.getData('text/plain');
    final text = data?.text?.trim() ?? '';
    if (text.isEmpty) return;
    _urlController.text = text;
    setState(() {});
  }

  void _submitInlineUrl() {
    final raw = _urlController.text.trim();
    if (raw.isEmpty) return;
    HapticFeedback.mediumImpact();
    FocusScope.of(context).unfocus();
    widget.onSubmitUrl(
      raw,
      mode: widget.prefs.mode,
      targetLanguage: widget.prefs.targetLanguage,
    );
    _urlController.clear();
    setState(() {});
  }

  Future<void> _pickLocalVideoFiles() async {
    if (widget.uploadingLocal) return;
    HapticFeedback.selectionClick();
    try {
      final result = await FilePicker.platform.pickFiles(
        type: FileType.video,
        allowMultiple: true,
      );
      if (result == null || result.files.isEmpty) return;
      final paths = result.files
          .map((f) => f.path)
          .whereType<String>()
          .where((p) => p.isNotEmpty)
          .toList();
      if (paths.isEmpty) return;
      await widget.onUploadLocalFiles(paths);
    } catch (_) {}
  }

  Future<void> _openWorkflowSettings({JobRecord? job}) async {
    final result = await showJobSettingsSheet(
      context: context,
      prefs: widget.prefs,
      job: job,
    );
    if (result == null || !mounted) return;

    if (job != null && result.applyToJobRerender) {
      await widget.onApplyJobSettings(job, result);
      return;
    }

    await widget.onSavePrefs(
      widget.prefs.copyWith(
        mode: result.mode,
        targetLanguage: result.targetLanguage,
        qualityPreset: result.preset,
        removeWatermark: result.vsrClean,
        removeHardsubs: result.vsrClean,
      ),
    );
  }

  Future<void> _openBatchQueueSheet() async {
    final ctrl = TextEditingController();
    final raw = await showHigBottomSheet<String>(
      context: context,
      maxHeightFraction: 0.72,
      builder: (ctx) {
        final sheetCard = HigColors.resolve(HigColors.sheetCard, ctx);
        final labelCol = HigColors.resolve(HigColors.label, ctx);
        final secCol = HigColors.resolve(HigColors.secondaryLabel, ctx);
        final fillQuat = HigColors.resolve(HigColors.fillQuaternary, ctx);

        return Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            HigSheetHeader(
              title: 'Batch Queue Episodes',
              subtitle:
                  '${widget.prefs.mode.shortLabel} · ${widget.prefs.targetLanguage.toUpperCase()} · ${widget.prefs.qualityPreset.label} preset',
              closeLabel: 'Cancel',
            ),
            Flexible(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(16, 14, 16, 22),
                child: SafeArea(
                  top: false,
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Paste multiple Bilibili URLs (one per line). All episodes queue hands-free on your PC GPU.',
                        style: HigTypography.footnote(ctx, color: secCol),
                      ),
                      const SizedBox(height: 12),
                      CupertinoTextField(
                        controller: ctrl,
                        placeholder:
                            'https://www.bilibili.com/video/BV...\nhttps://b23.tv/...',
                        maxLines: 6,
                        minLines: 4,
                        autofocus: true,
                        padding: const EdgeInsets.all(12),
                        decoration: BoxDecoration(
                          color: sheetCard,
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(
                            color: HigColors.resolve(HigColors.separator, ctx)
                                .withValues(alpha: 0.55),
                            width: 0.5,
                          ),
                        ),
                      ),
                      const SizedBox(height: 14),
                      Row(
                        children: [
                          HigTapScale(
                            onTap: () async {
                              final data =
                                  await Clipboard.getData('text/plain');
                              if (data?.text != null &&
                                  data!.text!.isNotEmpty) {
                                ctrl.text = data.text!;
                              }
                            },
                            child: Container(
                              height: 52,
                              padding:
                                  const EdgeInsets.symmetric(horizontal: 16),
                              alignment: Alignment.center,
                              decoration: BoxDecoration(
                                color: fillQuat,
                                borderRadius: BorderRadius.circular(14),
                              ),
                              child: Text(
                                'Paste',
                                style: TextStyle(
                                  fontSize: 15,
                                  fontWeight: FontWeight.w600,
                                  color: labelCol,
                                ),
                              ),
                            ),
                          ),
                          const SizedBox(width: 10),
                          Expanded(
                            child: HigPrimaryButton(
                              label: 'Queue All Hands-Free',
                              icon: CupertinoIcons.layers_alt_fill,
                              onPressed: () =>
                                  Navigator.of(ctx).pop(ctrl.text.trim()),
                            ),
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ],
        );
      },
    );

    ctrl.dispose();
    if (raw != null && raw.isNotEmpty) {
      final urls = BilibiliShareParser.parseBatchUrls(raw);
      if (urls.isNotEmpty) {
        await widget.onSubmitBatch(
          urls,
          mode: widget.prefs.mode,
          targetLanguage: widget.prefs.targetLanguage,
        );
      }
    }
  }

  void _openPcStatusSheet() {
    HapticFeedback.selectionClick();
    final d = widget.dashboard;
    final online = d?.workerOnline == true && widget.connectionError == null;
    final vramText = (d?.vramUsedGb != null && d?.vramTotalGb != null)
        ? '${d!.vramUsedGb!.toStringAsFixed(1)} / ${d.vramTotalGb!.toStringAsFixed(0)} GB VRAM'
        : 'VRAM telemetry idle';
    final utilText = d?.gpuUtilPct != null
        ? ' · ${d!.gpuUtilPct!.toStringAsFixed(0)}% GPU'
        : '';
    final modelText = d?.activeModelName != null
        ? '\nLoaded model: ${d!.activeModelName}'
        : '';

    showCupertinoModalPopup<void>(
      context: context,
      builder: (ctx) => CupertinoActionSheet(
        title: Text(d?.gpuName ?? 'Pipe PC Worker'),
        message: Text(
          widget.connectionError != null
              ? 'Server unreachable: ${widget.connectionError}'
              : '${online ? "Worker online" : "Worker paused"} · $vramText$utilText$modelText',
        ),
        actions: [
          if (widget.connectionError == null)
            CupertinoActionSheetAction(
              onPressed: () {
                Navigator.of(ctx).pop();
                widget.onToggleWorker(!online);
              },
              child: Text(online ? 'Pause GPU Worker' : 'Start GPU Worker'),
            ),
          CupertinoActionSheetAction(
            onPressed: () {
              Navigator.of(ctx).pop();
              widget.onOpenWebUi();
            },
            child: const Text('Open Desktop Web UI'),
          ),
          CupertinoActionSheetAction(
            onPressed: () {
              Navigator.of(ctx).pop();
              widget.onOpenSettings();
            },
            child: const Text('Server & Pipeline Settings'),
          ),
        ],
        cancelButton: CupertinoActionSheetAction(
          onPressed: () => Navigator.of(ctx).pop(),
          child: const Text('Close'),
        ),
      ),
    );
  }

  void _openJobQuickActions(JobRecord job) {
    showCupertinoModalPopup<void>(
      context: context,
      builder: (ctx) => CupertinoActionSheet(
        title: Text(job.cleanTitle, maxLines: 2),
        message: Text(
          '${job.statusLabel} · ${job.modeBadge} · ${job.presetLabel} · ${job.targetLanguage}',
        ),
        actions: [
          CupertinoActionSheetAction(
            isDefaultAction: true,
            onPressed: () {
              Navigator.of(ctx).pop();
              widget.onOpenEditor(job);
            },
            child: const Text('Open in Editor'),
          ),
          CupertinoActionSheetAction(
            onPressed: () {
              Navigator.of(ctx).pop();
              widget.onOpenJob(job);
            },
            child: const Text('Details, Export & Live Logs'),
          ),
          CupertinoActionSheetAction(
            onPressed: () {
              Navigator.of(ctx).pop();
              _openWorkflowSettings(job: job);
            },
            child: const Text('Video Settings & Preset'),
          ),
          if (job.isActive)
            CupertinoActionSheetAction(
              isDestructiveAction: true,
              onPressed: () {
                Navigator.of(ctx).pop();
                widget.onCancelJob(job.id);
              },
              child: const Text('Cancel Job'),
            ),
          if (job.status == 'failed' || job.status == 'cancelled')
            CupertinoActionSheetAction(
              onPressed: () {
                Navigator.of(ctx).pop();
                widget.onRetryJob(job.id);
              },
              child: const Text('Retry Job'),
            ),
          if (!job.isProcessing)
            CupertinoActionSheetAction(
              isDestructiveAction: true,
              onPressed: () {
                Navigator.of(ctx).pop();
                widget.onDeleteJob(job.id);
              },
              child: const Text('Delete Job'),
            ),
        ],
        cancelButton: CupertinoActionSheetAction(
          onPressed: () => Navigator.of(ctx).pop(),
          child: const Text('Close'),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final bg = HigColors.resolve(HigColors.groupedBackground, context);
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final fillQuat = HigColors.resolve(HigColors.fillQuaternary, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final indigo = HigColors.resolve(HigColors.indigo, context);

    final activeJob = widget.jobs.cast<JobRecord?>().firstWhere(
          (j) => j != null && j.isProcessing,
          orElse: () => null,
        );

    final activeCount = widget.jobs.where((j) => j.isActive).length;
    final reviewCount =
        widget.jobs.where((j) => j.status == 'awaiting_review').length;
    final doneCount = widget.jobs.where((j) => j.status == 'completed').length;

    final filteredJobs = widget.jobs.where((j) {
      switch (_filter) {
        case _QueueFilter.active:
          return j.isActive;
        case _QueueFilter.review:
          return j.status == 'awaiting_review';
        case _QueueFilter.done:
          return j.status == 'completed';
        case _QueueFilter.all:
          return true;
      }
    }).toList();

    final isOnline =
        widget.dashboard?.workerOnline == true && widget.connectionError == null;
    final pcStatusColor = widget.connectionError != null
        ? HigColors.resolve(HigColors.red, context)
        : isOnline
            ? HigColors.resolve(HigColors.green, context)
            : HigColors.resolve(HigColors.orange, context);
    final pcStatusTint = widget.connectionError != null
        ? HigColors.resolve(HigColors.redTint, context)
        : isOnline
            ? HigColors.resolve(HigColors.greenTint, context)
            : HigColors.resolve(HigColors.orangeTint, context);
    final pcStatusLabel = widget.connectionError != null
        ? 'Offline'
        : activeJob != null
            ? 'GPU Busy'
            : isOnline
                ? 'GPU Ready'
                : 'Paused';

    return CupertinoPageScaffold(
      backgroundColor: bg,
      child: CustomScrollView(
        physics: const BouncingScrollPhysics(
          parent: AlwaysScrollableScrollPhysics(),
        ),
        slivers: [
          CupertinoSliverRefreshControl(onRefresh: widget.onRefresh),
          SliverPadding(
            padding: EdgeInsets.fromLTRB(
              16,
              MediaQuery.of(context).padding.top + 14,
              16,
              114,
            ),
            sliver: SliverList(
              delegate: SliverChildListDelegate([
                // 1. Clean Apple HIG Large Title Header (matches reference)
                Padding(
                  padding: const EdgeInsets.only(bottom: 16, left: 2, right: 2),
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.end,
                    children: [
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              'PIPE STUDIO',
                              style: HigTypography.caption(
                                context,
                                color: secCol,
                                fontWeight: FontWeight.w600,
                              ).copyWith(letterSpacing: 0.7),
                            ),
                            const SizedBox(height: 1),
                            Text(
                              'Studio',
                              style: HigTypography.largeTitle(
                                context,
                                color: labelCol,
                              ),
                            ),
                          ],
                        ),
                      ),
                      HigTapScale(
                        onTap: _openPcStatusSheet,
                        child: Container(
                          height: 32,
                          padding: const EdgeInsets.symmetric(horizontal: 10),
                          margin: const EdgeInsets.only(bottom: 4),
                          decoration: BoxDecoration(
                            color: pcStatusTint,
                            borderRadius: BorderRadius.circular(999),
                          ),
                          child: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              if (widget.togglingWorker)
                                const CupertinoActivityIndicator(radius: 6)
                              else
                                Container(
                                  width: 7,
                                  height: 7,
                                  decoration: BoxDecoration(
                                    color: pcStatusColor,
                                    shape: BoxShape.circle,
                                  ),
                                ),
                              const SizedBox(width: 6),
                              Text(
                                pcStatusLabel,
                                style: TextStyle(
                                  fontSize: 12,
                                  fontWeight: FontWeight.w600,
                                  color: pcStatusColor,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                      const SizedBox(width: 8),
                      HigTapScale(
                        onTap: widget.onOpenAccount,
                        child: Container(
                          width: 36,
                          height: 36,
                          margin: const EdgeInsets.only(bottom: 2),
                          alignment: Alignment.center,
                          decoration: BoxDecoration(
                            shape: BoxShape.circle,
                            gradient: LinearGradient(
                              begin: Alignment.topLeft,
                              end: Alignment.bottomRight,
                              colors: [blue, indigo],
                            ),
                          ),
                          child: const Text(
                            'PS',
                            style: TextStyle(
                              fontSize: 12,
                              fontWeight: FontWeight.w700,
                              color: CupertinoColors.white,
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),

                // 2. OTA / Offline / Feedback Banners
                if (widget.updateState.hasUpdate) ...[
                  _OtaBannerCard(
                    state: widget.updateState,
                    onUpdateNow: widget.onDownloadUpdate,
                    onOpenDetails: widget.onOpenUpdateSettings,
                  ),
                  const SizedBox(height: 12),
                ],
                if (widget.connectionError != null) ...[
                  _OfflineBanner(
                    error: widget.connectionError!,
                    serverUrl: widget.prefs.normalizedServerUrl,
                    onRetry: widget.onRefresh,
                    onSettings: widget.onOpenSettings,
                  ),
                  const SizedBox(height: 12),
                ],
                if (widget.shareBanner != null) ...[
                  _FeedbackBanner(
                    banner: widget.shareBanner!,
                    onDismiss: widget.onDismissBanner,
                  ),
                  const SizedBox(height: 12),
                ],

                // 3. Clean Unified Start Project Card (exact reference hierarchy)
                _UnifiedMediaInputCard(
                  controller: _urlController,
                  prefs: widget.prefs,
                  uploadingLocal: widget.uploadingLocal,
                  onPickLocalFiles: _pickLocalVideoFiles,
                  onPaste: _pasteFromClipboard,
                  onSubmit: _submitInlineUrl,
                  onOpenBatch: _openBatchQueueSheet,
                  onOpenPresetSheet: () => _openWorkflowSettings(),
                ),
                const SizedBox(height: 14),

                if (widget.clipboardSuggestion != null) ...[
                  _ClipboardBar(
                    parsed: widget.clipboardSuggestion!,
                    modeLabel: widget.prefs.mode.shortLabel,
                    presetLabel: widget.prefs.qualityPreset.label,
                    onQueue: widget.onQueueClipboard,
                    onDismiss: widget.onDismissClipboard,
                  ),
                  const SizedBox(height: 14),
                ],

                if (activeJob != null) ...[
                  _NowProcessingHero(
                    job: activeJob,
                    latestLog: widget.activeJobLatestLog,
                    onTap: () => widget.onOpenJob(activeJob),
                  ),
                  const SizedBox(height: 16),
                ],

                // 4. Video Projects Header + Clean Filter Pills
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 2),
                  child: Row(
                    children: [
                      Text(
                        'VIDEO PROJECTS (${widget.jobs.length})',
                        style: HigTypography.caption(
                          context,
                          color: secCol,
                          fontWeight: FontWeight.w600,
                          tabular: true,
                        ).copyWith(letterSpacing: 0.4),
                      ),
                      const Spacer(),
                      HigTapScale(
                        onTap: _openBatchQueueSheet,
                        child: Text(
                          'Batch Queue',
                          style: HigTypography.caption(
                            context,
                            color: blue,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 10),
                SingleChildScrollView(
                  scrollDirection: Axis.horizontal,
                  physics: const BouncingScrollPhysics(),
                  child: Row(
                    children: [
                      _FilterPill(
                        label: 'All',
                        count: widget.jobs.length,
                        selected: _filter == _QueueFilter.all,
                        onTap: () => setState(() => _filter = _QueueFilter.all),
                      ),
                      const SizedBox(width: 8),
                      _FilterPill(
                        label: 'Active',
                        count: activeCount,
                        selected: _filter == _QueueFilter.active,
                        onTap: () =>
                            setState(() => _filter = _QueueFilter.active),
                      ),
                      const SizedBox(width: 8),
                      _FilterPill(
                        label: 'Review',
                        count: reviewCount,
                        selected: _filter == _QueueFilter.review,
                        onTap: () =>
                            setState(() => _filter = _QueueFilter.review),
                      ),
                      const SizedBox(width: 8),
                      _FilterPill(
                        label: 'Done',
                        count: doneCount,
                        selected: _filter == _QueueFilter.done,
                        onTap: () =>
                            setState(() => _filter = _QueueFilter.done),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 12),

                // 5. Rich Video Cards List
                if (widget.loading && widget.jobs.isEmpty)
                  HigInsetCard(
                    radius: 16,
                    padding: const EdgeInsets.symmetric(vertical: 42),
                    child: Column(
                      children: [
                        const CupertinoActivityIndicator(radius: 13),
                        const SizedBox(height: 12),
                        Text(
                          'Syncing projects from PC...',
                          style: HigTypography.footnote(context, color: secCol),
                        ),
                      ],
                    ),
                  )
                else if (filteredJobs.isEmpty)
                  HigInsetCard(
                    radius: 16,
                    padding: const EdgeInsets.symmetric(
                      horizontal: 20,
                      vertical: 34,
                    ),
                    child: Column(
                      children: [
                        Container(
                          width: 48,
                          height: 48,
                          decoration: BoxDecoration(
                            color: fillQuat,
                            borderRadius: BorderRadius.circular(14),
                          ),
                          child: Icon(
                            CupertinoIcons.film,
                            color: secCol,
                            size: 24,
                          ),
                        ),
                        const SizedBox(height: 12),
                        Text(
                          _filter == _QueueFilter.all
                              ? 'No video projects yet'
                              : 'No ${_filter.name} videos',
                          style: HigTypography.headline(
                            context,
                            color: labelCol,
                          ),
                        ),
                        const SizedBox(height: 4),
                        Text(
                          _filter == _QueueFilter.all
                              ? 'Pick a local video file above, paste a Bilibili URL, or share straight from Bilibili.'
                              : 'Switch back to All to inspect other projects.',
                          textAlign: TextAlign.center,
                          style: HigTypography.footnote(context, color: secCol),
                        ),
                      ],
                    ),
                  )
                else
                  for (final job in filteredJobs) ...[
                    VideoJobCard(
                      job: job,
                      thumbnailUrl: widget.thumbnailUrlFor(job.id),
                      onTap: () => widget.onOpenJob(job),
                      onLongPress: () => _openJobQuickActions(job),
                      onOpenSettings: () => _openWorkflowSettings(job: job),
                      onOpenEditor: () => widget.onOpenEditor(job),
                      onRetry:
                          (job.status == 'failed' || job.status == 'cancelled')
                              ? () => widget.onRetryJob(job.id)
                              : null,
                    ),
                    const SizedBox(height: 12),
                  ],
              ]),
            ),
          ),
        ],
      ),
    );
  }
}

class _UnifiedMediaInputCard extends StatelessWidget {
  final TextEditingController controller;
  final PipePreferences prefs;
  final bool uploadingLocal;
  final VoidCallback onPickLocalFiles;
  final VoidCallback onPaste;
  final VoidCallback onSubmit;
  final VoidCallback onOpenBatch;
  final VoidCallback onOpenPresetSheet;

  const _UnifiedMediaInputCard({
    required this.controller,
    required this.prefs,
    required this.uploadingLocal,
    required this.onPickLocalFiles,
    required this.onPaste,
    required this.onSubmit,
    required this.onOpenBatch,
    required this.onOpenPresetSheet,
  });

  @override
  Widget build(BuildContext context) {
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final tertCol = HigColors.resolve(HigColors.tertiaryLabel, context);
    final fillQuat = HigColors.resolve(HigColors.fillQuaternary, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final blueTint = HigColors.resolve(HigColors.blueTint, context);

    return HigInsetCard(
      radius: 18,
      padding: const EdgeInsets.all(15),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Text(
                'START AUTO-SUB PROJECT',
                style: HigTypography.caption(
                  context,
                  color: secCol,
                  fontWeight: FontWeight.w600,
                ).copyWith(letterSpacing: 0.35),
              ),
              const Spacer(),
              HigTapScale(
                onTap: onOpenPresetSheet,
                child: Container(
                  padding:
                      const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
                  decoration: BoxDecoration(
                    color: blueTint,
                    borderRadius: BorderRadius.circular(999),
                  ),
                  child: Text(
                    '${prefs.qualityPreset.label} · ${prefs.targetLanguage.toUpperCase()}',
                    style: TextStyle(
                      fontSize: 11,
                      fontWeight: FontWeight.w700,
                      color: blue,
                    ),
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),

          HigTapScale(
            onTap: uploadingLocal ? null : onPickLocalFiles,
            pressedScale: 0.985,
            child: Container(
              width: double.infinity,
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: fillQuat,
                borderRadius: BorderRadius.circular(14),
              ),
              child: Row(
                children: [
                  Container(
                    width: 42,
                    height: 42,
                    decoration: BoxDecoration(
                      color: blue,
                      borderRadius: BorderRadius.circular(12),
                    ),
                    child: uploadingLocal
                        ? const CupertinoActivityIndicator(
                            color: CupertinoColors.white,
                            radius: 9,
                          )
                        : const Icon(
                            CupertinoIcons.arrow_up_to_line,
                            size: 20,
                            color: CupertinoColors.white,
                          ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          uploadingLocal
                              ? 'Uploading video to PC...'
                              : 'Pick Video File',
                          style: HigTypography.subhead(
                            context,
                            color: labelCol,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        const SizedBox(height: 1),
                        Text(
                          'MP4, MKV, MOV from Gallery or Files',
                          style: HigTypography.caption(context, color: secCol),
                        ),
                      ],
                    ),
                  ),
                  Icon(
                    CupertinoIcons.chevron_right,
                    size: 16,
                    color: tertCol,
                  ),
                ],
              ),
            ),
          ),

          Padding(
            padding: const EdgeInsets.symmetric(vertical: 11),
            child: Row(
              children: [
                const Expanded(child: HigSeparator()),
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 10),
                  child: Text(
                    'or Paste URL',
                    style: HigTypography.caption2(context, color: tertCol),
                  ),
                ),
                const Expanded(child: HigSeparator()),
              ],
            ),
          ),

          Row(
            children: [
              Expanded(
                child: Container(
                  height: 44,
                  padding: const EdgeInsets.only(left: 11, right: 6),
                  decoration: BoxDecoration(
                    color: fillQuat,
                    borderRadius: BorderRadius.circular(13),
                  ),
                  child: Row(
                    children: [
                      Icon(CupertinoIcons.link, size: 16, color: secCol),
                      const SizedBox(width: 7),
                      Expanded(
                        child: CupertinoTextField(
                          controller: controller,
                          placeholder: 'Paste Bilibili link or BV...',
                          placeholderStyle: TextStyle(
                            fontSize: 13.5,
                            color: tertCol,
                          ),
                          style: TextStyle(fontSize: 13.5, color: labelCol),
                          decoration: null,
                          padding: EdgeInsets.zero,
                          textInputAction: TextInputAction.go,
                          onSubmitted: (_) => onSubmit(),
                        ),
                      ),
                      HigTapScale(
                        onTap: onPaste,
                        child: Container(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 9,
                            vertical: 5,
                          ),
                          decoration: BoxDecoration(
                            color: blueTint,
                            borderRadius: BorderRadius.circular(8),
                          ),
                          child: Text(
                            'Paste',
                            style: TextStyle(
                              fontSize: 11.5,
                              fontWeight: FontWeight.w600,
                              color: blue,
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(width: 8),
              HigTapScale(
                onTap: onSubmit,
                child: Container(
                  height: 44,
                  padding: const EdgeInsets.symmetric(horizontal: 16),
                  alignment: Alignment.center,
                  decoration: BoxDecoration(
                    color: blue,
                    borderRadius: BorderRadius.circular(13),
                  ),
                  child: const Text(
                    'Process',
                    style: TextStyle(
                      fontSize: 14,
                      fontWeight: FontWeight.w600,
                      color: CupertinoColors.white,
                    ),
                  ),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _OtaBannerCard extends StatelessWidget {
  final AppUpdateState state;
  final VoidCallback onUpdateNow;
  final VoidCallback onOpenDetails;

  const _OtaBannerCard({
    required this.state,
    required this.onUpdateNow,
    required this.onOpenDetails,
  });

  @override
  Widget build(BuildContext context) {
    final blue = HigColors.resolve(HigColors.blue, context);
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final fillTert = HigColors.resolve(HigColors.fillTertiary, context);
    final rel = state.remoteRelease!;

    return HigInsetCard(
      radius: 16,
      borderColor: blue.withValues(alpha: 0.5),
      borderWidth: 1,
      padding: const EdgeInsets.all(14),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(
                CupertinoIcons.arrow_down_circle_fill,
                size: 19,
                color: blue,
              ),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  'Update available: ${rel.displayLabel}',
                  style: HigTypography.subhead(
                    context,
                    color: labelCol,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
              if (rel.formattedSize.isNotEmpty)
                Text(
                  rel.formattedSize,
                  style: HigTypography.caption(
                    context,
                    color: secCol,
                    tabular: true,
                  ),
                ),
            ],
          ),
          if (rel.changelog.isNotEmpty) ...[
            const SizedBox(height: 5),
            Text(
              rel.changelog,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: HigTypography.caption(context, color: secCol),
            ),
          ],
          if (state.downloading) ...[
            const SizedBox(height: 10),
            ClipRRect(
              borderRadius: BorderRadius.circular(999),
              child: SizedBox(
                height: 6,
                width: double.infinity,
                child: Stack(
                  children: [
                    Container(color: fillTert),
                    FractionallySizedBox(
                      widthFactor: state.progress.clamp(0.0, 1.0),
                      child: Container(color: blue),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 5),
            Text(
              'Downloading APK... ${(state.progress * 100).round()}%',
              style: HigTypography.caption(
                context,
                color: blue,
                fontWeight: FontWeight.w600,
                tabular: true,
              ),
            ),
          ] else ...[
            const SizedBox(height: 10),
            Row(
              children: [
                Expanded(
                  child: HigTapScale(
                    onTap: onUpdateNow,
                    child: Container(
                      height: 38,
                      alignment: Alignment.center,
                      decoration: BoxDecoration(
                        color: blue,
                        borderRadius: BorderRadius.circular(10),
                      ),
                      child: const Text(
                        'Download & Install',
                        style: TextStyle(
                          fontSize: 13.5,
                          fontWeight: FontWeight.w600,
                          color: CupertinoColors.white,
                        ),
                      ),
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                HigTapScale(
                  onTap: onOpenDetails,
                  child: Container(
                    height: 38,
                    padding: const EdgeInsets.symmetric(horizontal: 14),
                    alignment: Alignment.center,
                    decoration: BoxDecoration(
                      color: HigColors.resolve(
                        HigColors.fillQuaternary,
                        context,
                      ),
                      borderRadius: BorderRadius.circular(10),
                    ),
                    child: Text(
                      'Details',
                      style: TextStyle(
                        fontSize: 13.5,
                        fontWeight: FontWeight.w600,
                        color: labelCol,
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ],
        ],
      ),
    );
  }
}

class _OfflineBanner extends StatelessWidget {
  final String error;
  final String serverUrl;
  final VoidCallback onRetry;
  final VoidCallback onSettings;

  const _OfflineBanner({
    required this.error,
    required this.serverUrl,
    required this.onRetry,
    required this.onSettings,
  });

  @override
  Widget build(BuildContext context) {
    final red = HigColors.resolve(HigColors.red, context);
    final redTint = HigColors.resolve(HigColors.redTint, context);
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);

    return HigInsetCard(
      radius: 16,
      backgroundColor: redTint,
      borderColor: red.withValues(alpha: 0.4),
      padding: const EdgeInsets.all(14),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(
                CupertinoIcons.exclamationmark_triangle_fill,
                size: 17,
                color: red,
              ),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  'PC Server Offline',
                  style: HigTypography.subhead(
                    context,
                    color: red,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 4),
          Text(
            serverUrl,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: HigTypography.caption(context, color: labelCol),
          ),
          const SizedBox(height: 2),
          Text(
            error,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: HigTypography.caption(context, color: secCol),
          ),
          const SizedBox(height: 10),
          Row(
            children: [
              HigTapScale(
                onTap: onRetry,
                child: Container(
                  padding:
                      const EdgeInsets.symmetric(horizontal: 14, vertical: 7),
                  decoration: BoxDecoration(
                    color: red,
                    borderRadius: BorderRadius.circular(10),
                  ),
                  child: const Text(
                    'Retry',
                    style: TextStyle(
                      fontSize: 13,
                      fontWeight: FontWeight.w600,
                      color: CupertinoColors.white,
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 8),
              HigTapScale(
                onTap: onSettings,
                child: Container(
                  padding:
                      const EdgeInsets.symmetric(horizontal: 14, vertical: 7),
                  decoration: BoxDecoration(
                    color: HigColors.resolve(
                      HigColors.secondaryBackground,
                      context,
                    ),
                    borderRadius: BorderRadius.circular(10),
                  ),
                  child: Text(
                    'Server Settings',
                    style: TextStyle(
                      fontSize: 13,
                      fontWeight: FontWeight.w600,
                      color: labelCol,
                    ),
                  ),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _FeedbackBanner extends StatelessWidget {
  final ShareBannerState banner;
  final VoidCallback onDismiss;

  const _FeedbackBanner({
    required this.banner,
    required this.onDismiss,
  });

  @override
  Widget build(BuildContext context) {
    final fg = banner.isError
        ? HigColors.resolve(HigColors.red, context)
        : banner.loading
            ? HigColors.resolve(HigColors.blue, context)
            : HigColors.resolve(HigColors.green, context);
    final bg = banner.isError
        ? HigColors.resolve(HigColors.redTint, context)
        : banner.loading
            ? HigColors.resolve(HigColors.blueTint, context)
            : HigColors.resolve(HigColors.greenTint, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);

    return HigInsetCard(
      radius: 14,
      backgroundColor: bg,
      borderColor: fg.withValues(alpha: 0.35),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
      child: Row(
        children: [
          if (banner.loading)
            CupertinoActivityIndicator(radius: 9, color: fg)
          else
            Icon(
              banner.isError
                  ? CupertinoIcons.xmark_circle_fill
                  : CupertinoIcons.checkmark_circle_fill,
              size: 19,
              color: fg,
            ),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  banner.title,
                  style: HigTypography.footnote(
                    context,
                    color: fg,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(height: 1),
                Text(
                  banner.subtitle,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: HigTypography.caption(context, color: secCol),
                ),
              ],
            ),
          ),
          if (!banner.loading)
            CupertinoButton(
              padding: EdgeInsets.zero,
              minimumSize: const Size(32, 32),
              onPressed: onDismiss,
              child: Icon(CupertinoIcons.xmark, size: 15, color: secCol),
            ),
        ],
      ),
    );
  }
}

class _ClipboardBar extends StatelessWidget {
  final ParsedBilibiliShare parsed;
  final String modeLabel;
  final String presetLabel;
  final VoidCallback onQueue;
  final VoidCallback onDismiss;

  const _ClipboardBar({
    required this.parsed,
    required this.modeLabel,
    required this.presetLabel,
    required this.onQueue,
    required this.onDismiss,
  });

  @override
  Widget build(BuildContext context) {
    final blue = HigColors.resolve(HigColors.blue, context);
    final blueTint = HigColors.resolve(HigColors.blueTint, context);
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);

    return HigInsetCard(
      radius: 14,
      borderColor: blue.withValues(alpha: 0.45),
      padding: const EdgeInsets.fromLTRB(12, 10, 8, 10),
      child: Row(
        children: [
          Container(
            width: 34,
            height: 34,
            decoration: BoxDecoration(
              color: blueTint,
              borderRadius: BorderRadius.circular(10),
            ),
            child: Icon(CupertinoIcons.doc_on_clipboard, size: 17, color: blue),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Bilibili link detected',
                  style: HigTypography.caption(
                    context,
                    color: blue,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                Text(
                  parsed.title ?? parsed.url,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: HigTypography.footnote(
                    context,
                    color: labelCol,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                Text(
                  '$modeLabel · $presetLabel',
                  style: HigTypography.caption2(context, color: secCol),
                ),
              ],
            ),
          ),
          const SizedBox(width: 6),
          HigTapScale(
            onTap: onQueue,
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 7),
              decoration: BoxDecoration(
                color: blue,
                borderRadius: BorderRadius.circular(10),
              ),
              child: const Text(
                'Queue',
                style: TextStyle(
                  fontSize: 12.5,
                  fontWeight: FontWeight.w600,
                  color: CupertinoColors.white,
                ),
              ),
            ),
          ),
          CupertinoButton(
            padding: EdgeInsets.zero,
            minimumSize: const Size(32, 32),
            onPressed: onDismiss,
            child: Icon(CupertinoIcons.xmark, size: 15, color: secCol),
          ),
        ],
      ),
    );
  }
}

class _NowProcessingHero extends StatelessWidget {
  final JobRecord job;
  final String? latestLog;
  final VoidCallback onTap;

  const _NowProcessingHero({
    required this.job,
    required this.latestLog,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final blue = HigColors.resolve(HigColors.blue, context);
    final indigo = HigColors.resolve(HigColors.indigo, context);
    final blueTint = HigColors.resolve(HigColors.blueTint, context);
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final fillTert = HigColors.resolve(HigColors.fillTertiary, context);

    return HigTapScale(
      onTap: onTap,
      pressedScale: 0.985,
      child: HigInsetCard(
        radius: 16,
        borderColor: blue.withValues(alpha: 0.45),
        borderWidth: 1,
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                HigPillBadge(
                  label: 'NOW PROCESSING',
                  foreground: blue,
                  background: blueTint,
                  showDot: true,
                  fontSize: 10.5,
                ),
                const Spacer(),
                Text(
                  '${job.progress.clamp(0, 100).round()}%',
                  style: HigTypography.headline(
                    context,
                    color: blue,
                    tabular: true,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Text(
              job.cleanTitle,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: HigTypography.headline(context, color: labelCol),
            ),
            const SizedBox(height: 2),
            Text(
              '${job.stageDisplayLabel} · ${job.modeBadge} · ${job.presetLabel}',
              style: HigTypography.caption(
                context,
                color: secCol,
                fontWeight: FontWeight.w500,
              ),
            ),
            const SizedBox(height: 10),
            ClipRRect(
              borderRadius: BorderRadius.circular(999),
              child: SizedBox(
                height: 6,
                width: double.infinity,
                child: Stack(
                  children: [
                    Container(color: fillTert),
                    FractionallySizedBox(
                      widthFactor: (job.progress / 100.0).clamp(0.03, 1.0),
                      child: Container(
                        decoration: BoxDecoration(
                          gradient: LinearGradient(colors: [blue, indigo]),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
            if (latestLog != null && latestLog!.trim().isNotEmpty) ...[
              const SizedBox(height: 8),
              Text(
                latestLog!,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: HigTypography.caption2(context, color: secCol),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _FilterPill extends StatelessWidget {
  final String label;
  final int count;
  final bool selected;
  final VoidCallback onTap;

  const _FilterPill({
    required this.label,
    required this.count,
    required this.selected,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final blue = HigColors.resolve(HigColors.blue, context);
    final surface = HigColors.resolve(HigColors.secondaryBackground, context);
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final sepCol = HigColors.resolve(HigColors.separator, context);

    return HigTapScale(
      onTap: onTap,
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 180),
        padding: const EdgeInsets.symmetric(horizontal: 13, vertical: 7),
        decoration: BoxDecoration(
          color: selected ? blue : surface,
          borderRadius: BorderRadius.circular(999),
          border: Border.all(
            color: selected ? blue : sepCol.withValues(alpha: 0.45),
            width: 0.6,
          ),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              label,
              style: TextStyle(
                fontSize: 13,
                fontWeight: FontWeight.w600,
                color: selected ? CupertinoColors.white : labelCol,
              ),
            ),
            const SizedBox(width: 5),
            Text(
              '$count',
              style: TextStyle(
                fontSize: 12,
                fontWeight: FontWeight.w600,
                color: selected
                    ? CupertinoColors.white.withValues(alpha: 0.85)
                    : secCol,
                fontFeatures: HigTypography.tabularFeatures,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
