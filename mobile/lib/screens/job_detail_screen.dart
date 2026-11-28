import 'dart:async';
import 'package:flutter/cupertino.dart';
import 'package:flutter/services.dart';
import 'package:url_launcher/url_launcher.dart';
import '../core/theme/hig_colors.dart';
import '../core/widgets/hig_components.dart';
import '../models/pipe_models.dart';
import '../models/pipe_preferences.dart';
import '../services/pipe_api_client.dart';
import '../theme/apple_theme.dart';
import 'hitl_review_screen.dart';

class JobDetailScreen extends StatefulWidget {
  final JobRecord initialJob;
  final PipeApiClient api;
  final PipePreferences prefs;
  final List<PublishAccount> publishAccounts;
  final VoidCallback onJobMutated;

  const JobDetailScreen({
    super.key,
    required this.initialJob,
    required this.api,
    required this.prefs,
    required this.publishAccounts,
    required this.onJobMutated,
  });

  @override
  State<JobDetailScreen> createState() => _JobDetailScreenState();
}

class _JobDetailScreenState extends State<JobDetailScreen> {
  late JobRecord _job;
  List<JobLogEntry> _logs = const [];
  bool _loadingLogs = true;
  bool _busy = false;
  bool _showAllStages = false;
  bool _newestFirst = true;
  Timer? _poll;

  @override
  void initState() {
    super.initState();
    _job = widget.initialJob;
    _refresh();
    _poll = Timer.periodic(const Duration(seconds: 3), (_) {
      if (mounted && _job.isActive) {
        _refresh(silent: true);
      }
    });
  }

  @override
  void dispose() {
    _poll?.cancel();
    super.dispose();
  }

  Future<void> _refresh({bool silent = false}) async {
    if (!silent && mounted) setState(() => _loadingLogs = true);
    try {
      final results = await Future.wait([
        widget.api.getJob(_job.id),
        widget.api.getJobLogs(_job.id, limit: 150),
      ]);
      if (!mounted) return;
      setState(() {
        _job = results[0] as JobRecord;
        _logs = results[1] as List<JobLogEntry>;
        _loadingLogs = false;
      });
    } catch (_) {
      if (mounted) setState(() => _loadingLogs = false);
    }
  }

  Future<void> _downloadExport(String fmt) async {
    HapticFeedback.selectionClick();
    final uri = Uri.parse(widget.api.exportDownloadUrl(_job.id, fmt));
    if (await canLaunchUrl(uri)) {
      await launchUrl(uri, mode: LaunchMode.externalApplication);
    }
  }

  void _openDownloadSheet() {
    HapticFeedback.selectionClick();
    showCupertinoModalPopup<void>(
      context: context,
      builder: (ctx) => CupertinoActionSheet(
        title: const Text('Download Output'),
        message: Text(_job.cleanTitle),
        actions: [
          CupertinoActionSheetAction(
            isDefaultAction: true,
            onPressed: () {
              Navigator.of(ctx).pop();
              _downloadExport('hardsub_mp4');
            },
            child: const Text('Final Video (MP4)'),
          ),
          CupertinoActionSheetAction(
            onPressed: () {
              Navigator.of(ctx).pop();
              _downloadExport('srt_id');
            },
            child: Text('Subtitles (${_job.targetLanguage} SRT)'),
          ),
          CupertinoActionSheetAction(
            onPressed: () {
              Navigator.of(ctx).pop();
              _downloadExport('srt_bilingual');
            },
            child: const Text('Bilingual Subtitles (SRT)'),
          ),
          if (_job.isDracinDubbing)
            CupertinoActionSheetAction(
              onPressed: () {
                Navigator.of(ctx).pop();
                _downloadExport('dubbing_mix');
              },
              child: const Text('Dubbed Audio Mix (WAV)'),
            ),
        ],
        cancelButton: CupertinoActionSheetAction(
          onPressed: () => Navigator.of(ctx).pop(),
          child: const Text('Cancel'),
        ),
      ),
    );
  }

  Future<void> _openPublishSheet() async {
    HapticFeedback.selectionClick();
    if (widget.publishAccounts.isEmpty) {
      showCupertinoDialog<void>(
        context: context,
        builder: (ctx) => CupertinoAlertDialog(
          title: const Text('No publish accounts'),
          content: const Text(
            'Connect Facebook, Instagram, or X accounts on your Pipe PC dashboard first.',
          ),
          actions: [
            CupertinoDialogAction(
              onPressed: () => Navigator.of(ctx).pop(),
              child: const Text('OK'),
            ),
          ],
        ),
      );
      return;
    }

    final selected = Set<String>.from(
      widget.prefs.autoPublishAccountIds.isNotEmpty
          ? widget.prefs.autoPublishAccountIds
          : [widget.publishAccounts.first.id],
    );
    final captionCtrl = TextEditingController(
      text: widget.prefs.autoPublishCaptionSuffix.isNotEmpty
          ? '${_job.cleanTitle}\n\n${widget.prefs.autoPublishCaptionSuffix}'
          : _job.cleanTitle,
    );

    final go = await showCupertinoDialog<bool>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setDlg) => CupertinoAlertDialog(
          title: const Text('Publish Video'),
          content: Padding(
            padding: const EdgeInsets.only(top: 10),
            child: Column(
              children: [
                for (final acc in widget.publishAccounts)
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Flexible(
                        child: Text(
                          '${acc.label} (${acc.platform})',
                          overflow: TextOverflow.ellipsis,
                          style: const TextStyle(fontSize: 13),
                        ),
                      ),
                      CupertinoSwitch(
                        value: selected.contains(acc.id),
                        onChanged: (v) => setDlg(() {
                          if (v) {
                            selected.add(acc.id);
                          } else {
                            selected.remove(acc.id);
                          }
                        }),
                      ),
                    ],
                  ),
                const SizedBox(height: 10),
                CupertinoTextField(
                  controller: captionCtrl,
                  maxLines: 3,
                  placeholder: 'Caption',
                  padding: const EdgeInsets.all(10),
                ),
              ],
            ),
          ),
          actions: [
            CupertinoDialogAction(
              onPressed: () => Navigator.of(ctx).pop(false),
              child: const Text('Cancel'),
            ),
            CupertinoDialogAction(
              isDefaultAction: true,
              onPressed: selected.isEmpty
                  ? null
                  : () => Navigator.of(ctx).pop(true),
              child: const Text('Publish'),
            ),
          ],
        ),
      ),
    );

    if (go != true || selected.isEmpty) return;
    setState(() => _busy = true);
    try {
      await widget.api.publishJob(
        _job.id,
        accountIds: selected.toList(),
        caption: captionCtrl.text.trim(),
      );
      HapticFeedback.heavyImpact();
      await _refresh(silent: true);
    } catch (e) {
      if (!mounted) return;
      showCupertinoDialog<void>(
        context: context,
        builder: (ctx) => CupertinoAlertDialog(
          title: const Text('Publish failed'),
          content: Text(e.toString()),
          actions: [
            CupertinoDialogAction(
              onPressed: () => Navigator.of(ctx).pop(),
              child: const Text('OK'),
            ),
          ],
        ),
      );
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _openReview() async {
    final approved = await Navigator.of(context).push<bool>(
      CupertinoPageRoute<bool>(
        builder: (_) => HitlReviewScreen(
          job: _job,
          api: widget.api,
          prefs: widget.prefs,
        ),
      ),
    );
    if (approved == true) {
      widget.onJobMutated();
      await _refresh();
    }
  }

  Future<void> _runAction(Future<void> Function() fn, {bool pop = false}) async {
    setState(() => _busy = true);
    try {
      await fn();
      widget.onJobMutated();
      if (pop && mounted) {
        Navigator.of(context).pop();
        return;
      }
      await _refresh();
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  void _openMoreActions() {
    HapticFeedback.selectionClick();
    showCupertinoModalPopup<void>(
      context: context,
      builder: (ctx) => CupertinoActionSheet(
        actions: [
          if (_job.status == 'completed' || _job.status == 'awaiting_review')
            CupertinoActionSheetAction(
              isDefaultAction: true,
              onPressed: () {
                Navigator.of(ctx).pop();
                _openReview();
              },
              child: const Text('Open Subtitle & Dubbing Editor'),
            ),
          if (_job.status == 'completed')
            CupertinoActionSheetAction(
              onPressed: () {
                Navigator.of(ctx).pop();
                _openDownloadSheet();
              },
              child: const Text('Download Outputs'),
            ),
          if (_job.isActive)
            CupertinoActionSheetAction(
              isDestructiveAction: true,
              onPressed: () {
                Navigator.of(ctx).pop();
                _runAction(() => widget.api.cancelJob(_job.id));
              },
              child: const Text('Cancel Job'),
            ),
          if (_job.status == 'failed' || _job.status == 'cancelled')
            CupertinoActionSheetAction(
              onPressed: () {
                Navigator.of(ctx).pop();
                _runAction(() => widget.api.retryJob(_job.id));
              },
              child: const Text('Retry Job'),
            ),
          if (!_job.isProcessing)
            CupertinoActionSheetAction(
              isDestructiveAction: true,
              onPressed: () {
                Navigator.of(ctx).pop();
                _runAction(() => widget.api.deleteJob(_job.id), pop: true);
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

  List<_PhaseSummary> _buildPhases() {
    const groups = [
      (
        title: 'Prepare',
        stages: ['download', 'audio_extract', 'audio_preprocessing', 'source_separation'],
      ),
      (
        title: 'Transcribe',
        stages: ['vad', 'asr_primary', 'asr_secondary', 'diarization', 'alignment'],
      ),
      (
        title: 'Translate',
        stages: ['emotion_analysis', 'translation', 'subtitle_export'],
      ),
      (
        title: 'Dub & Render',
        stages: ['dubbing', 'hardsub_render'],
      ),
    ];

    final byName = {for (final s in _job.stages) s.stageName: s};
    return groups.map((g) {
      final matched = g.stages
          .map((n) => byName[n])
          .whereType<JobStage>()
          .toList();
      if (matched.isEmpty) {
        return _PhaseSummary(title: g.title, state: 'pending');
      }
      if (matched.any((s) => s.status == 'failed')) {
        return _PhaseSummary(title: g.title, state: 'failed');
      }
      if (matched.any((s) => s.status == 'running')) {
        return _PhaseSummary(title: g.title, state: 'running');
      }
      final allDoneOrSkipped = matched.every(
        (s) => s.status == 'completed' || s.status == 'skipped',
      );
      if (allDoneOrSkipped) {
        return _PhaseSummary(title: g.title, state: 'completed');
      }
      return _PhaseSummary(title: g.title, state: 'pending');
    }).toList();
  }

  @override
  Widget build(BuildContext context) {
    final bg = CupertinoDynamicColor.resolve(AppleColors.background, context);
    final surface = CupertinoDynamicColor.resolve(AppleColors.surface, context);
    final surf2 = CupertinoDynamicColor.resolve(
      AppleColors.surfaceSecondary,
      context,
    );
    final labelCol = CupertinoDynamicColor.resolve(AppleColors.label, context);
    final secCol = CupertinoDynamicColor.resolve(
      AppleColors.secondaryLabel,
      context,
    );
    final sepCol = CupertinoDynamicColor.resolve(
      AppleColors.separator,
      context,
    );
    final accent = CupertinoDynamicColor.resolve(AppleColors.accent, context);
    final okCol = CupertinoDynamicColor.resolve(
      AppleColors.statusSuccess,
      context,
    );
    final errCol = CupertinoDynamicColor.resolve(
      AppleColors.statusError,
      context,
    );
    final errTint = CupertinoDynamicColor.resolve(
      AppleColors.statusErrorTint,
      context,
    );

    final phases = _buildPhases();
    final orderedLogs = _newestFirst ? _logs.reversed.toList() : _logs;
    final pct = _job.progress.clamp(0.0, 100.0);

    return CupertinoPageScaffold(
      backgroundColor: bg,
      navigationBar: CupertinoNavigationBar(
        middle: const Text('Job Detail'),
        trailing: CupertinoButton(
          padding: EdgeInsets.zero,
          minimumSize: const Size(44, 44),
          onPressed: _busy ? null : _openMoreActions,
          child: const Icon(CupertinoIcons.ellipsis_circle),
        ),
      ),
      child: Column(
        children: [
          Expanded(
            child: CustomScrollView(
              physics: const BouncingScrollPhysics(
                parent: AlwaysScrollableScrollPhysics(),
              ),
              slivers: [
                CupertinoSliverRefreshControl(onRefresh: () => _refresh()),
                SliverPadding(
                  padding: const EdgeInsets.fromLTRB(16, 14, 16, 28),
                  sliver: SliverList(
                    delegate: SliverChildListDelegate([
                      // 1. Progress & Summary Card
                      Container(
                        padding: const EdgeInsets.all(16),
                        decoration: BoxDecoration(
                          color: surface,
                          borderRadius: BorderRadius.circular(16),
                          border: Border.all(color: sepCol, width: 0.6),
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                Text(
                                  _job.stageDisplayLabel,
                                  style: TextStyle(
                                    fontSize: 13.5,
                                    fontWeight: FontWeight.w700,
                                    color: _job.status == 'failed'
                                        ? errCol
                                        : _job.status == 'completed'
                                            ? okCol
                                            : accent,
                                  ),
                                ),
                                const Spacer(),
                                Text(
                                  '${pct.round()}%',
                                  style: TextStyle(
                                    fontSize: 22,
                                    fontWeight: FontWeight.w700,
                                    fontFeatures: const [
                                      FontFeature.tabularFigures(),
                                    ],
                                    color: labelCol,
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 8),
                            Text(
                              _job.cleanTitle,
                              style: TextStyle(
                                fontSize: 17,
                                fontWeight: FontWeight.w700,
                                color: labelCol,
                              ),
                            ),
                            const SizedBox(height: 10),
                            ClipRRect(
                              borderRadius: BorderRadius.circular(4),
                              child: SizedBox(
                                height: 7,
                                width: double.infinity,
                                child: Stack(
                                  children: [
                                    Container(color: surf2),
                                    FractionallySizedBox(
                                      widthFactor: pct / 100.0,
                                      child: Container(
                                        color: _job.status == 'failed'
                                            ? errCol
                                            : _job.status == 'completed'
                                                ? okCol
                                                : accent,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            ),
                            const SizedBox(height: 12),
                            Wrap(
                              spacing: 6,
                              runSpacing: 6,
                              children: [
                                _DetailChip(text: _job.modeBadge),
                                _DetailChip(text: _job.presetLabel),
                                _DetailChip(text: _job.targetLanguage),
                                if (_job.isDracinDubbing)
                                  _DetailChip(text: _job.ttsShortLabel),
                                if (_job.hasVsrClean)
                                  const _DetailChip(text: 'VSR Clean'),
                                if (_job.formattedDuration != null)
                                  _DetailChip(text: _job.formattedDuration!),
                              ],
                            ),
                            if (_job.errorMessage != null &&
                                _job.errorMessage!.isNotEmpty) ...[
                              const SizedBox(height: 12),
                              Container(
                                width: double.infinity,
                                padding: const EdgeInsets.all(10),
                                decoration: BoxDecoration(
                                  color: errTint,
                                  borderRadius: BorderRadius.circular(10),
                                ),
                                child: Text(
                                  _job.errorMessage!,
                                  style: TextStyle(
                                    fontSize: 13,
                                    color: errCol,
                                    fontWeight: FontWeight.w500,
                                  ),
                                ),
                              ),
                            ],
                          ],
                        ),
                      ),
                      const SizedBox(height: 14),

                      // 2. 4-Phase Visual Pipeline Stepper
                      Container(
                        padding: const EdgeInsets.all(14),
                        decoration: BoxDecoration(
                          color: surface,
                          borderRadius: BorderRadius.circular(16),
                          border: Border.all(color: sepCol, width: 0.6),
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                Text(
                                  'Pipeline Progress',
                                  style: TextStyle(
                                    fontSize: 15,
                                    fontWeight: FontWeight.w700,
                                    color: labelCol,
                                  ),
                                ),
                                const Spacer(),
                                if (_job.stages.isNotEmpty)
                                  GestureDetector(
                                    onTap: () => setState(
                                      () => _showAllStages = !_showAllStages,
                                    ),
                                    child: Text(
                                      _showAllStages
                                          ? 'Hide stages'
                                          : 'All ${_job.stages.length} stages',
                                      style: TextStyle(
                                        fontSize: 13,
                                        fontWeight: FontWeight.w600,
                                        color: accent,
                                      ),
                                    ),
                                  ),
                              ],
                            ),
                            const SizedBox(height: 12),
                            Row(
                              children: [
                                for (final p in phases)
                                  Expanded(
                                    child: _PhasePill(phase: p),
                                  ),
                              ],
                            ),
                            if (_showAllStages && _job.stages.isNotEmpty) ...[
                              const SizedBox(height: 12),
                              Container(height: 0.5, color: sepCol),
                              const SizedBox(height: 8),
                              for (final s in _job.stages)
                                Padding(
                                  padding:
                                      const EdgeInsets.symmetric(vertical: 5),
                                  child: Row(
                                    children: [
                                      _stageIcon(context, s.status),
                                      const SizedBox(width: 8),
                                      Expanded(
                                        child: Text(
                                          s.stageName.replaceAll('_', ' '),
                                          style: TextStyle(
                                            fontSize: 13,
                                            color: labelCol,
                                          ),
                                        ),
                                      ),
                                      Text(
                                        s.status == 'running'
                                            ? '${s.progress.round()}%'
                                            : s.status,
                                        style: TextStyle(
                                          fontSize: 12,
                                          color: secCol,
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                            ],
                          ],
                        ),
                      ),
                      const SizedBox(height: 14),

                      // 3. Live Activity Logs (Newest-First)
                      Container(
                        padding: const EdgeInsets.all(14),
                        decoration: BoxDecoration(
                          color: surface,
                          borderRadius: BorderRadius.circular(16),
                          border: Border.all(color: sepCol, width: 0.6),
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                Text(
                                  'Live Activity (${_logs.length})',
                                  style: TextStyle(
                                    fontSize: 15,
                                    fontWeight: FontWeight.w700,
                                    color: labelCol,
                                  ),
                                ),
                                const Spacer(),
                                GestureDetector(
                                  onTap: () => setState(
                                    () => _newestFirst = !_newestFirst,
                                  ),
                                  child: Text(
                                    _newestFirst
                                        ? 'Newest first'
                                        : 'Oldest first',
                                    style: TextStyle(
                                      fontSize: 13,
                                      fontWeight: FontWeight.w600,
                                      color: accent,
                                    ),
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 10),
                            if (_loadingLogs && _logs.isEmpty)
                              const Padding(
                                padding: EdgeInsets.symmetric(vertical: 20),
                                child: Center(
                                  child: CupertinoActivityIndicator(),
                                ),
                              )
                            else if (orderedLogs.isEmpty)
                              Padding(
                                padding:
                                    const EdgeInsets.symmetric(vertical: 16),
                                child: Text(
                                  'No logs recorded yet.',
                                  style: TextStyle(fontSize: 13, color: secCol),
                                ),
                              )
                            else
                              for (final log in orderedLogs.take(40))
                                Container(
                                  margin: const EdgeInsets.only(bottom: 6),
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 10,
                                    vertical: 8,
                                  ),
                                  decoration: BoxDecoration(
                                    color: surf2,
                                    borderRadius: BorderRadius.circular(9),
                                  ),
                                  child: Column(
                                    crossAxisAlignment:
                                        CrossAxisAlignment.start,
                                    children: [
                                      Text(
                                        log.stageName.toUpperCase(),
                                        style: TextStyle(
                                          fontSize: 10.5,
                                          fontWeight: FontWeight.w700,
                                          color: log.level == 'ERROR'
                                              ? errCol
                                              : accent,
                                        ),
                                      ),
                                      const SizedBox(height: 2),
                                      Text(
                                        log.message,
                                        style: TextStyle(
                                          fontSize: 12.5,
                                          fontFamily: 'monospace',
                                          color: labelCol,
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                          ],
                        ),
                      ),
                    ]),
                  ),
                ),
              ],
            ),
          ),

          // Sticky Bottom Action Bar
          _BottomActionBar(
            job: _job,
            busy: _busy,
            onReview: _openReview,
            onPublish: _openPublishSheet,
            onDownload: _openDownloadSheet,
            onRetry: () => _runAction(() => widget.api.retryJob(_job.id)),
            onCancel: () => _runAction(() => widget.api.cancelJob(_job.id)),
          ),
        ],
      ),
    );
  }

  Widget _stageIcon(BuildContext context, String status) {
    switch (status) {
      case 'completed':
        return Icon(
          CupertinoIcons.checkmark_circle_fill,
          size: 16,
          color: CupertinoDynamicColor.resolve(
            AppleColors.statusSuccess,
            context,
          ),
        );
      case 'running':
        return const CupertinoActivityIndicator(radius: 7);
      case 'failed':
        return Icon(
          CupertinoIcons.xmark_circle_fill,
          size: 16,
          color: CupertinoDynamicColor.resolve(
            AppleColors.statusError,
            context,
          ),
        );
      default:
        return Icon(
          CupertinoIcons.circle,
          size: 15,
          color: CupertinoDynamicColor.resolve(
            AppleColors.secondaryLabel,
            context,
          ),
        );
    }
  }
}

class _PhaseSummary {
  final String title;
  final String state;
  const _PhaseSummary({required this.title, required this.state});
}

class _PhasePill extends StatelessWidget {
  final _PhaseSummary phase;
  const _PhasePill({required this.phase});

  @override
  Widget build(BuildContext context) {
    final accent = CupertinoDynamicColor.resolve(AppleColors.accent, context);
    final okCol = CupertinoDynamicColor.resolve(
      AppleColors.statusSuccess,
      context,
    );
    final errCol = CupertinoDynamicColor.resolve(
      AppleColors.statusError,
      context,
    );
    final secCol = CupertinoDynamicColor.resolve(
      AppleColors.secondaryLabel,
      context,
    );

    final (icon, col) = switch (phase.state) {
      'completed' => (CupertinoIcons.checkmark_circle_fill, okCol),
      'running' => (CupertinoIcons.bolt_circle_fill, accent),
      'failed' => (CupertinoIcons.xmark_circle_fill, errCol),
      _ => (CupertinoIcons.circle, secCol),
    };

    return Column(
      children: [
        Icon(icon, size: 20, color: col),
        const SizedBox(height: 5),
        Text(
          phase.title,
          textAlign: TextAlign.center,
          style: TextStyle(
            fontSize: 11.5,
            fontWeight:
                phase.state == 'running' ? FontWeight.w700 : FontWeight.w500,
            color: col,
          ),
        ),
      ],
    );
  }
}

class _DetailChip extends StatelessWidget {
  final String text;
  const _DetailChip({required this.text});

  @override
  Widget build(BuildContext context) {
    final surf2 = CupertinoDynamicColor.resolve(
      AppleColors.surfaceSecondary,
      context,
    );
    final secCol = CupertinoDynamicColor.resolve(
      AppleColors.secondaryLabel,
      context,
    );
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
      decoration: BoxDecoration(
        color: surf2,
        borderRadius: BorderRadius.circular(7),
      ),
      child: Text(
        text,
        style: TextStyle(
          fontSize: 12,
          fontWeight: FontWeight.w600,
          color: secCol,
        ),
      ),
    );
  }
}

class _BottomActionBar extends StatelessWidget {
  final JobRecord job;
  final bool busy;
  final VoidCallback onReview;
  final VoidCallback onPublish;
  final VoidCallback onDownload;
  final VoidCallback onRetry;
  final VoidCallback onCancel;

  const _BottomActionBar({
    required this.job,
    required this.busy,
    required this.onReview,
    required this.onPublish,
    required this.onDownload,
    required this.onRetry,
    required this.onCancel,
  });

  @override
  Widget build(BuildContext context) {
    final surf2 = CupertinoDynamicColor.resolve(
      AppleColors.surfaceSecondary,
      context,
    );
    final labelCol = CupertinoDynamicColor.resolve(AppleColors.label, context);
    final sepCol = CupertinoDynamicColor.resolve(
      AppleColors.separator,
      context,
    );
    final errCol = CupertinoDynamicColor.resolve(
      AppleColors.statusError,
      context,
    );
    final errTint = CupertinoDynamicColor.resolve(
      AppleColors.statusErrorTint,
      context,
    );

    Widget content;
    if (job.status == 'awaiting_review') {
      content = HigPrimaryButton(
        label: 'Open Subtitle & Dubbing Editor',
        icon: CupertinoIcons.slider_horizontal_below_rectangle,
        onPressed: busy ? null : onReview,
      );
    } else if (job.status == 'completed') {
      content = Row(
        children: [
          Expanded(
            flex: 4,
            child: HigTapScale(
              onTap: busy ? null : onReview,
              child: Container(
                height: 48,
                alignment: Alignment.center,
                decoration: BoxDecoration(
                  color: HigColors.resolve(HigColors.blueTint, context),
                  borderRadius: BorderRadius.circular(13),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(
                      CupertinoIcons.pencil,
                      size: 16,
                      color: HigColors.resolve(HigColors.blue, context),
                    ),
                    const SizedBox(width: 5),
                    Text(
                      'Editor',
                      style: TextStyle(
                        fontSize: 14.5,
                        fontWeight: FontWeight.w600,
                        color: HigColors.resolve(HigColors.blue, context),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
          const SizedBox(width: 8),
          Expanded(
            flex: 4,
            child: HigTapScale(
              onTap: busy ? null : onDownload,
              child: Container(
                height: 48,
                alignment: Alignment.center,
                decoration: BoxDecoration(
                  color: surf2,
                  borderRadius: BorderRadius.circular(13),
                ),
                child: Text(
                  'Download',
                  style: TextStyle(
                    fontSize: 14.5,
                    fontWeight: FontWeight.w600,
                    color: labelCol,
                  ),
                ),
              ),
            ),
          ),
          const SizedBox(width: 8),
          Expanded(
            flex: 4,
            child: HigTapScale(
              onTap: busy ? null : onPublish,
              child: Container(
                height: 48,
                alignment: Alignment.center,
                decoration: BoxDecoration(
                  color: HigColors.resolve(HigColors.blue, context),
                  borderRadius: BorderRadius.circular(13),
                ),
                child: const Text(
                  'Publish',
                  style: TextStyle(
                    fontSize: 14.5,
                    fontWeight: FontWeight.w600,
                    color: CupertinoColors.white,
                  ),
                ),
              ),
            ),
          ),
        ],
      );
    } else if (job.status == 'failed' || job.status == 'cancelled') {
      content = HigPrimaryButton(
        label: 'Retry Job',
        icon: CupertinoIcons.arrow_clockwise,
        onPressed: busy ? null : onRetry,
      );
    } else {
      content = HigTapScale(
        onTap: busy ? null : onCancel,
        child: Container(
          width: double.infinity,
          height: 48,
          alignment: Alignment.center,
          decoration: BoxDecoration(
            color: errTint,
            borderRadius: BorderRadius.circular(13),
          ),
          child: Text(
            'Cancel Job',
            style: TextStyle(
              fontSize: 15.5,
              fontWeight: FontWeight.w700,
              color: errCol,
            ),
          ),
        ),
      );
    }

    return HigGlassBar(
      padding: const EdgeInsets.fromLTRB(16, 10, 16, 12),
      border: Border(top: BorderSide(color: sepCol, width: 0.5)),
      child: SafeArea(top: false, child: content),
    );
  }
}
