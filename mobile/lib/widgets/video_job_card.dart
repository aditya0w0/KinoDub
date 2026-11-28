import 'package:flutter/cupertino.dart';
import 'package:flutter/services.dart';
import '../core/theme/hig_colors.dart';
import '../core/theme/hig_typography.dart';
import '../core/widgets/hig_components.dart';
import '../models/pipe_models.dart';

/// Clean Apple HIG (iOS 18) Video Card matching the SubFlow reference proportions:
/// - Left thumbnail (104x76, 12px radius) with source pill, play circle, duration pill
/// - Right column: crisp 1-line title, muted subtitle, 2 clean tinted badges
///   (`DUB · ZH→EN` / `Translate · ZH→EN` + `Studio`/`Balance`/`Low`)
/// - Hairline separator + 2 spacious equal buttons (`Setting` | `Edit Video`)
class VideoJobCard extends StatelessWidget {
  final JobRecord job;
  final String thumbnailUrl;
  final VoidCallback onTap;
  final VoidCallback onLongPress;
  final VoidCallback onOpenSettings;
  final VoidCallback onOpenEditor;
  final VoidCallback? onRetry;

  const VideoJobCard({
    super.key,
    required this.job,
    required this.thumbnailUrl,
    required this.onTap,
    required this.onLongPress,
    required this.onOpenSettings,
    required this.onOpenEditor,
    this.onRetry,
  });

  List<Color> _placeholderGradient() {
    const palettes = <List<Color>>[
      [Color(0xFF1E3A8A), Color(0xFF5856D6)],
      [Color(0xFF7C2D12), Color(0xFFEA580C)],
      [Color(0xFF0F2027), Color(0xFF2C5364)],
      [Color(0xFF2B1055), Color(0xFF4B2E83)],
    ];
    return palettes[job.id.hashCode.abs() % palettes.length];
  }

  ({Color fg, Color bg, IconData icon}) _presetStyle(BuildContext context) {
    switch (job.presetLabel) {
      case 'Studio':
        return (
          fg: HigColors.resolve(HigColors.blue, context),
          bg: HigColors.resolve(HigColors.blueTint, context),
          icon: CupertinoIcons.mic_fill,
        );
      case 'Low':
        return (
          fg: HigColors.resolve(HigColors.orange, context),
          bg: HigColors.resolve(HigColors.orangeTint, context),
          icon: CupertinoIcons.bolt_fill,
        );
      case 'Balance':
      default:
        return (
          fg: HigColors.resolve(HigColors.green, context),
          bg: HigColors.resolve(HigColors.greenTint, context),
          icon: CupertinoIcons.slider_horizontal_3,
        );
    }
  }

  @override
  Widget build(BuildContext context) {
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final fillQuat = HigColors.resolve(HigColors.fillQuaternary, context);
    final fillTert = HigColors.resolve(HigColors.fillTertiary, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final blueTint = HigColors.resolve(HigColors.blueTint, context);
    final indigo = HigColors.resolve(HigColors.indigo, context);
    final indigoTint = HigColors.resolve(HigColors.indigoTint, context);
    final orange = HigColors.resolve(HigColors.orange, context);
    final orangeTint = HigColors.resolve(HigColors.orangeTint, context);
    final red = HigColors.resolve(HigColors.red, context);
    final redTint = HigColors.resolve(HigColors.redTint, context);

    final preset = _presetStyle(context);

    final String rightLabel;
    final IconData rightIcon;
    final Color rightFg;
    final Color rightBg;
    final VoidCallback rightTap;

    if (onRetry != null &&
        (job.status == 'failed' || job.status == 'cancelled')) {
      rightLabel = 'Retry';
      rightIcon = CupertinoIcons.arrow_clockwise;
      rightFg = red;
      rightBg = redTint;
      rightTap = onRetry!;
    } else if (job.status == 'awaiting_review') {
      rightLabel = 'Review & Edit';
      rightIcon = CupertinoIcons.pencil;
      rightFg = orange;
      rightBg = orangeTint;
      rightTap = onOpenEditor;
    } else if (job.isProcessing) {
      rightLabel = 'Progress';
      rightIcon = CupertinoIcons.waveform_path_ecg;
      rightFg = blue;
      rightBg = blueTint;
      rightTap = onTap;
    } else {
      rightLabel = 'Edit Video';
      rightIcon = CupertinoIcons.pencil;
      rightFg = blue;
      rightBg = blueTint;
      rightTap = onOpenEditor;
    }

    return GestureDetector(
      onLongPress: () {
        HapticFeedback.mediumImpact();
        onLongPress();
      },
      child: HigInsetCard(
        radius: 16,
        padding: const EdgeInsets.all(13),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            HigTapScale(
              onTap: onTap,
              pressedScale: 0.985,
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  _ThumbnailBox(
                    url: thumbnailUrl,
                    gradient: _placeholderGradient(),
                    sourceLabel: job.sourceTypeLabel,
                    durationLabel: job.formattedDuration,
                    isProcessing: job.isProcessing,
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: SizedBox(
                      height: 76,
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                job.cleanTitle,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: HigTypography.subhead(
                                  context,
                                  color: labelCol,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                              const SizedBox(height: 2),
                              Text(
                                job.sourceSubtitle,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: HigTypography.caption(
                                  context,
                                  color: secCol,
                                ),
                              ),
                            ],
                          ),
                          // Clean 2-pill badge row matching reference
                          Row(
                            children: [
                              Flexible(
                                child: _CompactChip(
                                  icon: job.isDracinDubbing
                                      ? CupertinoIcons.mic_fill
                                      : CupertinoIcons.captions_bubble_fill,
                                  label: job.isDracinDubbing
                                      ? 'DUB · ZH→${job.targetLanguage}'
                                      : 'Translate · ZH→${job.targetLanguage}',
                                  fg: job.isDracinDubbing ? indigo : labelCol,
                                  bg: job.isDracinDubbing
                                      ? indigoTint
                                      : fillTert,
                                ),
                              ),
                              const SizedBox(width: 6),
                              _CompactChip(
                                icon: preset.icon,
                                label: job.presetLabel,
                                fg: preset.fg,
                                bg: preset.bg,
                              ),
                            ],
                          ),
                        ],
                      ),
                    ),
                  ),
                ],
              ),
            ),

            if (job.isProcessing) ...[
              const SizedBox(height: 10),
              Row(
                children: [
                  Expanded(
                    child: Text(
                      job.stageDisplayLabel,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: HigTypography.caption(
                        context,
                        color: blue,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  Text(
                    '${job.progress.clamp(0, 100).round()}%',
                    style: HigTypography.caption(
                      context,
                      color: blue,
                      fontWeight: FontWeight.w700,
                      tabular: true,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 5),
              ClipRRect(
                borderRadius: BorderRadius.circular(999),
                child: SizedBox(
                  height: 5,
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
            ],

            if (job.status == 'failed' &&
                job.errorMessage != null &&
                job.errorMessage!.trim().isNotEmpty) ...[
              const SizedBox(height: 8),
              Text(
                job.errorMessage!,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: HigTypography.caption(context, color: red),
              ),
            ],

            const Padding(
              padding: EdgeInsets.symmetric(vertical: 11),
              child: HigSeparator(),
            ),
            Row(
              children: [
                Expanded(
                  child: HigTapScale(
                    onTap: onOpenSettings,
                    child: Container(
                      height: 38,
                      decoration: BoxDecoration(
                        color: fillQuat,
                        borderRadius: BorderRadius.circular(11),
                      ),
                      child: Row(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          Icon(
                            CupertinoIcons.gear_alt,
                            size: 15,
                            color: labelCol,
                          ),
                          const SizedBox(width: 6),
                          Text(
                            'Setting',
                            style: TextStyle(
                              fontSize: 13.5,
                              fontWeight: FontWeight.w600,
                              color: labelCol,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: HigTapScale(
                    onTap: rightTap,
                    child: Container(
                      height: 38,
                      decoration: BoxDecoration(
                        color: rightBg,
                        borderRadius: BorderRadius.circular(11),
                      ),
                      child: Row(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          Icon(rightIcon, size: 15, color: rightFg),
                          const SizedBox(width: 6),
                          Text(
                            rightLabel,
                            style: TextStyle(
                              fontSize: 13.5,
                              fontWeight: FontWeight.w600,
                              color: rightFg,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

class _ThumbnailBox extends StatelessWidget {
  final String url;
  final List<Color> gradient;
  final String sourceLabel;
  final String? durationLabel;
  final bool isProcessing;

  const _ThumbnailBox({
    required this.url,
    required this.gradient,
    required this.sourceLabel,
    required this.durationLabel,
    required this.isProcessing,
  });

  @override
  Widget build(BuildContext context) {
    return ClipRRect(
      borderRadius: BorderRadius.circular(12),
      child: SizedBox(
        width: 104,
        height: 76,
        child: Stack(
          fit: StackFit.expand,
          children: [
            DecoratedBox(
              decoration: BoxDecoration(
                gradient: LinearGradient(
                  begin: Alignment.topLeft,
                  end: Alignment.bottomRight,
                  colors: gradient,
                ),
              ),
            ),
            Image.network(
              url,
              fit: BoxFit.cover,
              cacheWidth: 320,
              errorBuilder: (_, _, _) => const SizedBox.shrink(),
              loadingBuilder: (ctx, child, progress) {
                if (progress == null) return child;
                return const SizedBox.shrink();
              },
            ),
            const DecoratedBox(
              decoration: BoxDecoration(
                gradient: LinearGradient(
                  begin: Alignment.topCenter,
                  end: Alignment.bottomCenter,
                  colors: [Color(0x20000000), Color(0x48000000)],
                ),
              ),
            ),
            Center(
              child: Container(
                width: 30,
                height: 30,
                decoration: const BoxDecoration(
                  color: Color(0x75000000),
                  shape: BoxShape.circle,
                ),
                child: isProcessing
                    ? const CupertinoActivityIndicator(
                        radius: 7,
                        color: CupertinoColors.white,
                      )
                    : const Icon(
                        CupertinoIcons.play_fill,
                        size: 13,
                        color: CupertinoColors.white,
                      ),
              ),
            ),
            Positioned(
              top: 5,
              left: 5,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 5.5, vertical: 2),
                decoration: BoxDecoration(
                  color: const Color(0x90000000),
                  borderRadius: BorderRadius.circular(5),
                ),
                child: Text(
                  sourceLabel,
                  style: const TextStyle(
                    fontSize: 9.5,
                    fontWeight: FontWeight.w600,
                    color: CupertinoColors.white,
                    height: 1.1,
                  ),
                ),
              ),
            ),
            if (durationLabel != null)
              Positioned(
                bottom: 5,
                right: 5,
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 5.5,
                    vertical: 2,
                  ),
                  decoration: BoxDecoration(
                    color: const Color(0xA6000000),
                    borderRadius: BorderRadius.circular(5),
                  ),
                  child: Text(
                    durationLabel!,
                    style: const TextStyle(
                      fontSize: 9.5,
                      fontWeight: FontWeight.w600,
                      color: CupertinoColors.white,
                      fontFeatures: HigTypography.tabularFeatures,
                      height: 1.1,
                    ),
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}

class _CompactChip extends StatelessWidget {
  final IconData icon;
  final String label;
  final Color fg;
  final Color bg;

  const _CompactChip({
    required this.icon,
    required this.label,
    required this.fg,
    required this.bg,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 7.5, vertical: 3.5),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(7),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: 11, color: fg),
          const SizedBox(width: 4),
          Flexible(
            child: Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontSize: 10.5,
                fontWeight: FontWeight.w700,
                color: fg,
                height: 1.1,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
