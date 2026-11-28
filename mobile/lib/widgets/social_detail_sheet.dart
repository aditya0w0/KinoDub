import 'dart:math' as math;
import 'package:flutter/cupertino.dart';
import 'package:flutter/services.dart';
import '../core/theme/hig_colors.dart';
import '../core/theme/hig_typography.dart';
import '../core/widgets/hig_components.dart';
import '../services/social_analytics_repository.dart';

/// Presents the Apple HIG (iOS 18) Social Platform Detail Sheet
/// (Facebook Page, YouTube, TikTok, etc.) with follower count, 7-day views
/// bar chart (`CustomPainter`), and top-performing auto-subbed videos.
Future<bool?> showSocialDetailSheet({
  required BuildContext context,
  required SocialAccountAnalytics account,
}) {
  return showHigBottomSheet<bool>(
    context: context,
    maxHeightFraction: 0.88,
    builder: (ctx) => _SocialDetailSheetBody(account: account),
  );
}

class _SocialDetailSheetBody extends StatefulWidget {
  final SocialAccountAnalytics account;

  const _SocialDetailSheetBody({required this.account});

  @override
  State<_SocialDetailSheetBody> createState() => _SocialDetailSheetBodyState();
}

class _SocialDetailSheetBodyState extends State<_SocialDetailSheetBody> {
  late bool _connected;

  @override
  void initState() {
    super.initState();
    _connected = widget.account.connected;
  }

  @override
  Widget build(BuildContext context) {
    final acc = widget.account;
    final sheetCard = HigColors.resolve(HigColors.sheetCard, context);
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final green = HigColors.resolve(HigColors.green, context);
    final greenTint = HigColors.resolve(HigColors.greenTint, context);
    final indigo = HigColors.resolve(HigColors.indigo, context);
    final indigoTint = HigColors.resolve(HigColors.indigoTint, context);
    final blueTint = HigColors.resolve(HigColors.blueTint, context);
    final fillQuat = HigColors.resolve(HigColors.fillQuaternary, context);

    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        HigSheetHeader(
          title: acc.platform,
          subtitle: acc.handle,
          closeLabel: 'Done',
          onClose: () => Navigator.of(context).pop(_connected),
        ),
        Flexible(
          child: SingleChildScrollView(
            physics: const BouncingScrollPhysics(),
            padding: const EdgeInsets.fromLTRB(16, 14, 16, 26),
            child: SafeArea(
              top: false,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  // 1. Account Identity + Connection Toggle
                  HigInsetCard(
                    backgroundColor: sheetCard,
                    radius: 16,
                    padding: const EdgeInsets.all(14),
                    child: Row(
                      children: [
                        Container(
                          width: 48,
                          height: 48,
                          alignment: Alignment.center,
                          decoration: BoxDecoration(
                            color: acc.brandColor,
                            borderRadius: BorderRadius.circular(14),
                          ),
                          child: acc.iconData != null
                              ? Icon(
                                  acc.iconData,
                                  size: 22,
                                  color: CupertinoColors.white,
                                )
                              : Text(
                                  acc.iconGlyph,
                                  style: const TextStyle(
                                    fontSize: 22,
                                    fontWeight: FontWeight.w800,
                                    color: CupertinoColors.white,
                                  ),
                                ),
                        ),
                        const SizedBox(width: 12),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                acc.name,
                                style: HigTypography.headline(
                                  context,
                                  color: labelCol,
                                ),
                              ),
                              const SizedBox(height: 2),
                              Row(
                                children: [
                                  HigPillBadge(
                                    label: _connected
                                        ? 'Connected'
                                        : 'Disconnected',
                                    foreground: _connected ? green : secCol,
                                    background:
                                        _connected ? greenTint : fillQuat,
                                    showDot: _connected,
                                    fontSize: 10.5,
                                    padding: const EdgeInsets.symmetric(
                                      horizontal: 8,
                                      vertical: 3,
                                    ),
                                  ),
                                  const SizedBox(width: 6),
                                  Text(
                                    acc.monthlyGrowth,
                                    style: HigTypography.caption(
                                      context,
                                      color: green,
                                      fontWeight: FontWeight.w700,
                                      tabular: true,
                                    ),
                                  ),
                                ],
                              ),
                            ],
                          ),
                        ),
                        CupertinoSwitch(
                          value: _connected,
                          activeTrackColor: green,
                          onChanged: (v) {
                            HapticFeedback.selectionClick();
                            setState(() => _connected = v);
                          },
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 12),

                  // 2. KPI Metrics Strip (Views / Followers / Avg Watch)
                  Row(
                    children: [
                      Expanded(
                        child: _KpiTile(
                          backgroundColor: sheetCard,
                          label: 'Total Views',
                          value: acc.formattedViews,
                          valueColor: blue,
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: _KpiTile(
                          backgroundColor: sheetCard,
                          label: 'Followers',
                          value: acc.followersLabel,
                          valueColor: labelCol,
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: _KpiTile(
                          backgroundColor: sheetCard,
                          label: 'Avg Watch',
                          value: acc.avgWatchTime,
                          valueColor: labelCol,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 14),

                  // 3. 7-Day Views Bar Chart (CustomPainter)
                  HigInsetCard(
                    backgroundColor: sheetCard,
                    radius: 16,
                    padding: const EdgeInsets.all(14),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            Text(
                              '7-DAY VIEWS TREND',
                              style: HigTypography.caption2(
                                context,
                                color: secCol,
                                fontWeight: FontWeight.w700,
                              ).copyWith(letterSpacing: 0.4),
                            ),
                            const Spacer(),
                            Text(
                              acc.monthlyGrowth,
                              style: HigTypography.caption(
                                context,
                                color: green,
                                fontWeight: FontWeight.w700,
                                tabular: true,
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 14),
                        SizedBox(
                          height: 112,
                          width: double.infinity,
                          child: CustomPaint(
                            painter: _SevenDayBarChartPainter(
                              values: acc.sevenDayViewsNormalized,
                              primaryColor: acc.brandColor == const Color(0xFF1C1C1E)
                                  ? blue
                                  : acc.brandColor,
                              trackColor: fillQuat,
                            ),
                          ),
                        ),
                        const SizedBox(height: 8),
                        Row(
                          mainAxisAlignment: MainAxisAlignment.spaceAround,
                          children: [
                            for (final d in acc.sevenDayLabels)
                              Text(
                                d,
                                style: HigTypography.caption2(
                                  context,
                                  color: secCol,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                          ],
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 16),

                  // 4. Top Performing Auto-Subbed Videos
                  Padding(
                    padding: const EdgeInsets.only(left: 4, bottom: 8),
                    child: Text(
                      'TOP AUTO-SUBBED VIDEOS',
                      style: HigTypography.caption2(
                        context,
                        color: secCol,
                        fontWeight: FontWeight.w700,
                      ).copyWith(letterSpacing: 0.4),
                    ),
                  ),
                  HigInsetCard(
                    backgroundColor: sheetCard,
                    radius: 16,
                    child: Column(
                      children: [
                        for (int i = 0; i < acc.topVideos.length; i++) ...[
                          if (i > 0) const HigSeparator(indent: 14),
                          Padding(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 14,
                              vertical: 12,
                            ),
                            child: Row(
                              children: [
                                Expanded(
                                  child: Column(
                                    crossAxisAlignment: CrossAxisAlignment.start,
                                    children: [
                                      Text(
                                        acc.topVideos[i].title,
                                        maxLines: 1,
                                        overflow: TextOverflow.ellipsis,
                                        style: HigTypography.subhead(
                                          context,
                                          color: labelCol,
                                          fontWeight: FontWeight.w600,
                                        ),
                                      ),
                                      const SizedBox(height: 5),
                                      Row(
                                        children: [
                                          HigPillBadge(
                                            label: acc.topVideos[i].modeBadge,
                                            foreground:
                                                acc.topVideos[i].modeBadge == 'DUB'
                                                    ? indigo
                                                    : labelCol,
                                            background:
                                                acc.topVideos[i].modeBadge == 'DUB'
                                                    ? indigoTint
                                                    : fillQuat,
                                            fontSize: 10,
                                            padding: const EdgeInsets.symmetric(
                                              horizontal: 7,
                                              vertical: 2.5,
                                            ),
                                          ),
                                          const SizedBox(width: 6),
                                          HigPillBadge(
                                            label: acc.topVideos[i].presetBadge,
                                            foreground: blue,
                                            background: blueTint,
                                            fontSize: 10,
                                            padding: const EdgeInsets.symmetric(
                                              horizontal: 7,
                                              vertical: 2.5,
                                            ),
                                          ),
                                        ],
                                      ),
                                    ],
                                  ),
                                ),
                                const SizedBox(width: 10),
                                Column(
                                  crossAxisAlignment: CrossAxisAlignment.end,
                                  children: [
                                    Text(
                                      acc.topVideos[i].viewsLabel,
                                      style: HigTypography.headline(
                                        context,
                                        color: blue,
                                        tabular: true,
                                      ),
                                    ),
                                    Text(
                                      'views',
                                      style: HigTypography.caption2(
                                        context,
                                        color: secCol,
                                      ),
                                    ),
                                  ],
                                ),
                              ],
                            ),
                          ),
                        ],
                      ],
                    ),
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

class _KpiTile extends StatelessWidget {
  final Color backgroundColor;
  final String label;
  final String value;
  final Color valueColor;

  const _KpiTile({
    required this.backgroundColor,
    required this.label,
    required this.value,
    required this.valueColor,
  });

  @override
  Widget build(BuildContext context) {
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    return HigInsetCard(
      backgroundColor: backgroundColor,
      radius: 14,
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 11),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            label,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: HigTypography.caption2(
              context,
              color: secCol,
              fontWeight: FontWeight.w600,
            ),
          ),
          const SizedBox(height: 4),
          Text(
            value,
            style: HigTypography.headline(
              context,
              color: valueColor,
              tabular: true,
            ),
          ),
        ],
      ),
    );
  }
}

class _SevenDayBarChartPainter extends CustomPainter {
  final List<double> values;
  final Color primaryColor;
  final Color trackColor;

  _SevenDayBarChartPainter({
    required this.values,
    required this.primaryColor,
    required this.trackColor,
  });

  @override
  void paint(Canvas canvas, Size size) {
    if (values.isEmpty) return;
    final count = values.length;
    final maxVal = values.reduce(math.max).clamp(1.0, double.infinity);
    final slotW = size.width / count;
    final barW = math.min(26.0, slotW * 0.54);

    final trackPaint = Paint()..color = trackColor;
    final normalPaint = Paint()..color = primaryColor.withValues(alpha: 0.45);
    final peakPaint = Paint()..color = primaryColor;

    for (int i = 0; i < count; i++) {
      final left = slotW * i + (slotW - barW) / 2;
      final trackRect = RRect.fromRectAndRadius(
        Rect.fromLTWH(left, 0, barW, size.height),
        const Radius.circular(8),
      );
      canvas.drawRRect(trackRect, trackPaint);

      final frac = (values[i] / maxVal).clamp(0.08, 1.0);
      final barH = size.height * frac;
      final barRect = RRect.fromRectAndRadius(
        Rect.fromLTWH(left, size.height - barH, barW, barH),
        const Radius.circular(8),
      );
      final isPeak = values[i] >= maxVal - 0.01;
      canvas.drawRRect(barRect, isPeak ? peakPaint : normalPaint);
    }
  }

  @override
  bool shouldRepaint(covariant _SevenDayBarChartPainter oldDelegate) =>
      oldDelegate.values != values ||
      oldDelegate.primaryColor != primaryColor ||
      oldDelegate.trackColor != trackColor;
}
