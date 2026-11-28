import 'package:flutter/cupertino.dart';
import 'package:flutter/services.dart';
import '../core/theme/hig_colors.dart';
import '../core/theme/hig_typography.dart';
import '../core/widgets/hig_components.dart';
import '../models/pipe_models.dart';
import '../models/pipe_preferences.dart';

/// Result returned when the user applies settings in [showJobSettingsSheet].
class JobSettingsResult {
  final SharePipelineMode mode;
  final String targetLanguage;
  final PipeQualityPreset preset;
  final bool vsrClean;
  final bool applyToJobRerender;

  const JobSettingsResult({
    required this.mode,
    required this.targetLanguage,
    required this.preset,
    required this.vsrClean,
    required this.applyToJobRerender,
  });
}

/// Clean Apple HIG (iOS 18) Video / Workflow Settings Bottom Sheet.
/// Keeps the surface uncluttered: Mode (Dracin Dub / Subs Auto / Review),
/// Target Language, VSR Video Cleanup, and Quality Preset (Studio / Balance / Low).
/// All technical backend parameters are cleanly bound inside [PipeQualityPreset].
Future<JobSettingsResult?> showJobSettingsSheet({
  required BuildContext context,
  required PipePreferences prefs,
  JobRecord? job,
}) {
  final initialMode = job == null
      ? prefs.mode
      : job.isDracinDubbing
          ? SharePipelineMode.dracinMode
          : job.isAutoBypass
              ? SharePipelineMode.autoBypassHitl
              : SharePipelineMode.standardFlow;

  final initialLang = job == null
      ? prefs.targetLanguage
      : job.targetLanguage.toLowerCase() == 'id'
          ? 'id'
          : 'en';

  final initialPreset = job == null
      ? prefs.qualityPreset
      : PipeQualityPresetX.fromKey(job.presetLabel);

  final initialVsr = job == null
      ? (prefs.removeWatermark || prefs.removeHardsubs)
      : job.hasVsrClean;

  final canRerenderJob = job != null &&
      (job.status == 'completed' || job.status == 'awaiting_review');

  return showHigBottomSheet<JobSettingsResult>(
    context: context,
    maxHeightFraction: 0.88,
    builder: (ctx) => _JobSettingsSheetBody(
      job: job,
      initialMode: initialMode,
      initialLang: initialLang,
      initialPreset: initialPreset,
      initialVsr: initialVsr,
      canRerenderJob: canRerenderJob,
    ),
  );
}

class _JobSettingsSheetBody extends StatefulWidget {
  final JobRecord? job;
  final SharePipelineMode initialMode;
  final String initialLang;
  final PipeQualityPreset initialPreset;
  final bool initialVsr;
  final bool canRerenderJob;

  const _JobSettingsSheetBody({
    required this.job,
    required this.initialMode,
    required this.initialLang,
    required this.initialPreset,
    required this.initialVsr,
    required this.canRerenderJob,
  });

  @override
  State<_JobSettingsSheetBody> createState() => _JobSettingsSheetBodyState();
}

class _JobSettingsSheetBodyState extends State<_JobSettingsSheetBody> {
  late SharePipelineMode _mode;
  late String _targetLang;
  late PipeQualityPreset _preset;
  late bool _vsrClean;

  @override
  void initState() {
    super.initState();
    _mode = widget.initialMode;
    _targetLang = widget.initialLang;
    _preset = widget.initialPreset;
    _vsrClean = widget.initialVsr;
  }

  void _apply({required bool rerender}) {
    HapticFeedback.mediumImpact();
    Navigator.of(context).pop(
      JobSettingsResult(
        mode: _mode,
        targetLanguage: _targetLang,
        preset: _preset,
        vsrClean: _vsrClean,
        applyToJobRerender: rerender,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final sheetCard = HigColors.resolve(HigColors.sheetCard, context);
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final blueTint = HigColors.resolve(HigColors.blueTint, context);
    final green = HigColors.resolve(HigColors.green, context);
    final greenTint = HigColors.resolve(HigColors.greenTint, context);
    final orange = HigColors.resolve(HigColors.orange, context);
    final orangeTint = HigColors.resolve(HigColors.orangeTint, context);

    final isForJob = widget.job != null;

    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        HigSheetHeader(
          title: isForJob ? 'Video Settings' : 'Studio Workflow Preset',
          subtitle: isForJob
              ? widget.job!.cleanTitle
              : 'Applies cleanly to URL, Batch & Local File uploads',
          closeLabel: 'Close',
        ),
        Flexible(
          child: SingleChildScrollView(
            physics: const BouncingScrollPhysics(),
            padding: const EdgeInsets.fromLTRB(16, 14, 16, 22),
            child: SafeArea(
              top: false,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  // 1. AI Mode Selector
                  _SectionLabel('AI PIPELINE MODE'),
                  const SizedBox(height: 8),
                  HigSegmentedControl<SharePipelineMode>(
                    groupValue: _mode,
                    onValueChanged: (m) => setState(() => _mode = m),
                    children: const {
                      SharePipelineMode.dracinMode: Padding(
                        padding: EdgeInsets.symmetric(vertical: 7),
                        child: Text(
                          'Dracin Dub',
                          style: TextStyle(
                            fontSize: 13,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ),
                      SharePipelineMode.autoBypassHitl: Padding(
                        padding: EdgeInsets.symmetric(vertical: 7),
                        child: Text(
                          'Subs Auto',
                          style: TextStyle(
                            fontSize: 13,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ),
                      SharePipelineMode.standardFlow: Padding(
                        padding: EdgeInsets.symmetric(vertical: 7),
                        child: Text(
                          'Review',
                          style: TextStyle(
                            fontSize: 13,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ),
                    },
                  ),
                  const SizedBox(height: 6),
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 4),
                    child: Text(
                      _mode.subtitle,
                      style: HigTypography.caption(context, color: secCol),
                    ),
                  ),

                  const SizedBox(height: 18),

                  // 2. Language & VSR Cleanup
                  _SectionLabel('LANGUAGE & VIDEO CLEANUP'),
                  const SizedBox(height: 8),
                  HigInsetCard(
                    backgroundColor: sheetCard,
                    radius: 14,
                    child: Column(
                      children: [
                        Padding(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 14,
                            vertical: 10,
                          ),
                          child: Row(
                            children: [
                              Expanded(
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Text(
                                      'Target Language',
                                      style: HigTypography.subhead(
                                        context,
                                        color: labelCol,
                                        fontWeight: FontWeight.w500,
                                      ),
                                    ),
                                    Text(
                                      'Source: Chinese (Auto)',
                                      style: HigTypography.caption(
                                        context,
                                        color: secCol,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                              SizedBox(
                                width: 136,
                                child: HigSegmentedControl<String>(
                                  groupValue: _targetLang,
                                  onValueChanged: (v) =>
                                      setState(() => _targetLang = v),
                                  children: const {
                                    'en': Padding(
                                      padding: EdgeInsets.symmetric(vertical: 4),
                                      child: Text(
                                        'EN',
                                        style: TextStyle(
                                          fontSize: 13,
                                          fontWeight: FontWeight.w600,
                                        ),
                                      ),
                                    ),
                                    'id': Padding(
                                      padding: EdgeInsets.symmetric(vertical: 4),
                                      child: Text(
                                        'ID',
                                        style: TextStyle(
                                          fontSize: 13,
                                          fontWeight: FontWeight.w600,
                                        ),
                                      ),
                                    ),
                                  },
                                ),
                              ),
                            ],
                          ),
                        ),
                        const HigSeparator(indent: 14),
                        Padding(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 14,
                            vertical: 10,
                          ),
                          child: Row(
                            children: [
                              Expanded(
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Text(
                                      'VSR Clean Video',
                                      style: HigTypography.subhead(
                                        context,
                                        color: labelCol,
                                        fontWeight: FontWeight.w500,
                                      ),
                                    ),
                                    Text(
                                      'Erase watermarks & burned-in Chinese subs',
                                      style: HigTypography.caption(
                                        context,
                                        color: secCol,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                              const SizedBox(width: 10),
                              CupertinoSwitch(
                                value: _vsrClean,
                                activeTrackColor: green,
                                onChanged: (v) {
                                  HapticFeedback.selectionClick();
                                  setState(() => _vsrClean = v);
                                },
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),

                  const SizedBox(height: 18),

                  // 3. Quality Preset (Studio / Balance / Low)
                  _SectionLabel('QUALITY PRESET'),
                  const SizedBox(height: 8),
                  HigInsetCard(
                    backgroundColor: sheetCard,
                    radius: 14,
                    child: Column(
                      children: [
                        _PresetOptionRow(
                          preset: PipeQualityPreset.studio,
                          selected: _preset == PipeQualityPreset.studio,
                          icon: CupertinoIcons.mic_fill,
                          iconColor: blue,
                          iconBg: blueTint,
                          title: 'Studio',
                          description:
                              'Maximum accuracy · Qwen3-TTS 1.7B Acting, clean vocal-free BGM bed & lip-sync.',
                          onTap: () => setState(
                            () => _preset = PipeQualityPreset.studio,
                          ),
                        ),
                        const HigSeparator(indent: 58),
                        _PresetOptionRow(
                          preset: PipeQualityPreset.balanced,
                          selected: _preset == PipeQualityPreset.balanced,
                          icon: CupertinoIcons.slider_horizontal_3,
                          iconColor: green,
                          iconBg: greenTint,
                          title: 'Balance',
                          description:
                              'Recommended · Qwen3-TTS 1.7B Acting, clean BGM+SFX bed & fast 1080p render.',
                          onTap: () => setState(
                            () => _preset = PipeQualityPreset.balanced,
                          ),
                        ),
                        const HigSeparator(indent: 58),
                        _PresetOptionRow(
                          preset: PipeQualityPreset.low,
                          selected: _preset == PipeQualityPreset.low,
                          icon: CupertinoIcons.bolt_fill,
                          iconColor: orange,
                          iconBg: orangeTint,
                          title: 'Low',
                          description:
                              'Fastest turnaround · Lightweight 0.6B voice & 720p for quick drafts.',
                          onTap: () =>
                              setState(() => _preset = PipeQualityPreset.low),
                        ),
                      ],
                    ),
                  ),

                  if (isForJob && !widget.canRerenderJob) ...[
                    const SizedBox(height: 10),
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 4),
                      child: Text(
                        'This job is currently ${widget.job!.statusLabel.toLowerCase()}. Saving updates your default preset for new jobs.',
                        style: HigTypography.caption(context, color: secCol),
                      ),
                    ),
                  ],

                  const SizedBox(height: 18),

                  // 4. Primary CTA
                  if (widget.canRerenderJob) ...[
                    HigPrimaryButton(
                      label: 'Apply & Re-render Video',
                      icon: CupertinoIcons.sparkles,
                      onPressed: () => _apply(rerender: true),
                    ),
                    const SizedBox(height: 8),
                    Center(
                      child: CupertinoButton(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 12,
                          vertical: 6,
                        ),
                        onPressed: () => _apply(rerender: false),
                        child: Text(
                          'Save as Default Preset Only',
                          style: TextStyle(
                            fontSize: 14,
                            fontWeight: FontWeight.w600,
                            color: blue,
                          ),
                        ),
                      ),
                    ),
                  ] else
                    HigPrimaryButton(
                      label: isForJob
                          ? 'Save as Default Preset'
                          : 'Apply Settings',
                      icon: CupertinoIcons.checkmark_alt,
                      onPressed: () => _apply(rerender: false),
                    ),
                ],
              ),
            ),
          ),
        ),
      ],
    );
  }
}

class _SectionLabel extends StatelessWidget {
  final String text;

  const _SectionLabel(this.text);

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(left: 4),
      child: Text(
        text,
        style: HigTypography.caption(
          context,
          color: HigColors.resolve(HigColors.secondaryLabel, context),
          fontWeight: FontWeight.w600,
        ).copyWith(letterSpacing: 0.4),
      ),
    );
  }
}

class _PresetOptionRow extends StatelessWidget {
  final PipeQualityPreset preset;
  final bool selected;
  final IconData icon;
  final Color iconColor;
  final Color iconBg;
  final String title;
  final String description;
  final VoidCallback onTap;

  const _PresetOptionRow({
    required this.preset,
    required this.selected,
    required this.icon,
    required this.iconColor,
    required this.iconBg,
    required this.title,
    required this.description,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final blue = HigColors.resolve(HigColors.blue, context);

    return HigTapScale(
      onTap: onTap,
      pressedScale: 0.985,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
        child: Row(
          children: [
            Container(
              width: 34,
              height: 34,
              decoration: BoxDecoration(
                color: iconBg,
                borderRadius: BorderRadius.circular(10),
              ),
              child: Icon(icon, size: 17, color: iconColor),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    title,
                    style: HigTypography.subhead(
                      context,
                      color: labelCol,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const SizedBox(height: 2),
                  Text(
                    description,
                    style: HigTypography.caption(context, color: secCol),
                  ),
                ],
              ),
            ),
            const SizedBox(width: 8),
            SizedBox(
              width: 22,
              child: selected
                  ? Icon(
                      CupertinoIcons.checkmark_alt,
                      size: 19,
                      color: blue,
                    )
                  : const SizedBox.shrink(),
            ),
          ],
        ),
      ),
    );
  }
}
