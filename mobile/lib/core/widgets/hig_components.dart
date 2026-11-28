import 'dart:ui';
import 'package:flutter/cupertino.dart';
import 'package:flutter/services.dart';
import '../theme/hig_colors.dart';
import '../theme/hig_typography.dart';

/// Translucent frosted-glass container matching iOS 18 navigation & tab bars.
class HigGlassBar extends StatelessWidget {
  final Widget child;
  final Border? border;
  final EdgeInsetsGeometry? padding;
  final BorderRadius? borderRadius;

  const HigGlassBar({
    super.key,
    required this.child,
    this.border,
    this.padding,
    this.borderRadius,
  });

  @override
  Widget build(BuildContext context) {
    final bg = HigColors.resolve(HigColors.glassBar, context);
    final content = Container(
      padding: padding,
      decoration: BoxDecoration(
        color: bg,
        border: border,
        borderRadius: borderRadius,
      ),
      child: child,
    );

    final blurred = BackdropFilter(
      filter: ImageFilter.blur(sigmaX: 22, sigmaY: 22),
      child: content,
    );

    if (borderRadius != null) {
      return ClipRRect(borderRadius: borderRadius!, child: blurred);
    }
    return ClipRect(child: blurred);
  }
}

/// Elevated Apple HIG inset-grouped surface card (no heavy Material shadows).
class HigInsetCard extends StatelessWidget {
  final Widget child;
  final EdgeInsetsGeometry? padding;
  final EdgeInsetsGeometry? margin;
  final double radius;
  final Color? backgroundColor;
  final Color? borderColor;
  final double borderWidth;

  const HigInsetCard({
    super.key,
    required this.child,
    this.padding,
    this.margin,
    this.radius = 14,
    this.backgroundColor,
    this.borderColor,
    this.borderWidth = 0.5,
  });

  @override
  Widget build(BuildContext context) {
    final surface = backgroundColor ??
        HigColors.resolve(HigColors.secondaryBackground, context);
    final sep = borderColor ??
        HigColors.resolve(HigColors.separator, context).withValues(alpha: 0.45);

    return Container(
      margin: margin,
      decoration: BoxDecoration(
        color: surface,
        borderRadius: BorderRadius.circular(radius),
        border: Border.all(color: sep, width: borderWidth),
      ),
      child: ClipRRect(
        borderRadius: BorderRadius.circular(radius),
        child: padding != null ? Padding(padding: padding!, child: child) : child,
      ),
    );
  }
}

/// Hairline iOS divider.
class HigSeparator extends StatelessWidget {
  final double indent;
  final double endIndent;

  const HigSeparator({super.key, this.indent = 0, this.endIndent = 0});

  @override
  Widget build(BuildContext context) {
    return Container(
      height: 0.5,
      margin: EdgeInsets.only(left: indent, right: endIndent),
      color: HigColors.resolve(HigColors.separator, context),
    );
  }
}

/// Compact iOS tinted pill badge (used for GPU Ready, status, mode, and presets).
class HigPillBadge extends StatelessWidget {
  final String label;
  final Color foreground;
  final Color background;
  final IconData? icon;
  final bool showDot;
  final EdgeInsetsGeometry padding;
  final double fontSize;

  const HigPillBadge({
    super.key,
    required this.label,
    required this.foreground,
    required this.background,
    this.icon,
    this.showDot = false,
    this.padding = const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
    this.fontSize = 11,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: padding,
      decoration: BoxDecoration(
        color: background,
        borderRadius: BorderRadius.circular(999),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (showDot) ...[
            Container(
              width: 6.5,
              height: 6.5,
              decoration: BoxDecoration(
                color: foreground,
                shape: BoxShape.circle,
              ),
            ),
            const SizedBox(width: 5),
          ] else if (icon != null) ...[
            Icon(icon, size: fontSize + 1, color: foreground),
            const SizedBox(width: 4),
          ],
          Text(
            label,
            style: TextStyle(
              fontSize: fontSize,
              fontWeight: FontWeight.w600,
              color: foreground,
              height: 1.15,
            ),
          ),
        ],
      ),
    );
  }
}

/// Native iOS subtle scale + opacity tap feedback with optional haptics.
class HigTapScale extends StatefulWidget {
  final Widget child;
  final VoidCallback? onTap;
  final bool haptic;
  final double pressedScale;

  const HigTapScale({
    super.key,
    required this.child,
    this.onTap,
    this.haptic = true,
    this.pressedScale = 0.97,
  });

  @override
  State<HigTapScale> createState() => _HigTapScaleState();
}

class _HigTapScaleState extends State<HigTapScale> {
  bool _pressed = false;

  void _setPressed(bool v) {
    if (_pressed != v && mounted) {
      setState(() => _pressed = v);
    }
  }

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTapDown: widget.onTap != null ? (_) => _setPressed(true) : null,
      onTapUp: widget.onTap != null ? (_) => _setPressed(false) : null,
      onTapCancel: widget.onTap != null ? () => _setPressed(false) : null,
      onTap: widget.onTap != null
          ? () {
              if (widget.haptic) HapticFeedback.selectionClick();
              widget.onTap!();
            }
          : null,
      child: AnimatedScale(
        scale: _pressed ? widget.pressedScale : 1.0,
        duration: const Duration(milliseconds: 110),
        curve: Curves.easeOut,
        child: AnimatedOpacity(
          opacity: _pressed ? 0.78 : 1.0,
          duration: const Duration(milliseconds: 110),
          child: widget.child,
        ),
      ),
    );
  }
}

/// Full-width Apple HIG primary CTA button (14px radius, 52px min height).
class HigPrimaryButton extends StatelessWidget {
  final String label;
  final VoidCallback? onPressed;
  final bool loading;
  final Color? backgroundColor;
  final IconData? icon;

  const HigPrimaryButton({
    super.key,
    required this.label,
    required this.onPressed,
    this.loading = false,
    this.backgroundColor,
    this.icon,
  });

  @override
  Widget build(BuildContext context) {
    final bg = backgroundColor ?? HigColors.resolve(HigColors.blue, context);
    final disabled = onPressed == null || loading;

    return HigTapScale(
      onTap: disabled ? null : onPressed,
      child: AnimatedOpacity(
        opacity: disabled ? 0.55 : 1.0,
        duration: const Duration(milliseconds: 150),
        child: Container(
          width: double.infinity,
          height: 52,
          alignment: Alignment.center,
          decoration: BoxDecoration(
            color: bg,
            borderRadius: BorderRadius.circular(14),
          ),
          child: loading
              ? const CupertinoActivityIndicator(color: CupertinoColors.white)
              : Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    if (icon != null) ...[
                      Icon(icon, size: 18, color: CupertinoColors.white),
                      const SizedBox(width: 8),
                    ],
                    Text(
                      label,
                      style: const TextStyle(
                        fontSize: 17,
                        fontWeight: FontWeight.w600,
                        letterSpacing: -0.25,
                        color: CupertinoColors.white,
                      ),
                    ),
                  ],
                ),
        ),
      ),
    );
  }
}

/// Haptic-enabled iOS sliding segmented control matching HIG iOS 18 tokens.
class HigSegmentedControl<T extends Object> extends StatelessWidget {
  final T groupValue;
  final Map<T, Widget> children;
  final ValueChanged<T> onValueChanged;

  const HigSegmentedControl({
    super.key,
    required this.groupValue,
    required this.children,
    required this.onValueChanged,
  });

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: double.infinity,
      child: CupertinoSlidingSegmentedControl<T>(
        groupValue: groupValue,
        backgroundColor: HigColors.resolve(HigColors.segmentTrack, context),
        thumbColor: HigColors.resolve(HigColors.segmentThumb, context),
        children: children,
        onValueChanged: (value) {
          if (value != null && value != groupValue) {
            HapticFeedback.selectionClick();
            onValueChanged(value);
          }
        },
      ),
    );
  }
}

/// Presents an iOS 18 rounded bottom sheet with grabber handle and spring curve.
Future<T?> showHigBottomSheet<T>({
  required BuildContext context,
  required WidgetBuilder builder,
  double maxHeightFraction = 0.88,
}) {
  HapticFeedback.selectionClick();
  return showCupertinoModalPopup<T>(
    context: context,
    barrierColor: const Color(0x70000000),
    builder: (ctx) {
      final media = MediaQuery.of(ctx);
      final sheetBg = HigColors.resolve(HigColors.sheetBackground, ctx);
      final grabberCol = HigColors.resolve(HigColors.tertiaryLabel, ctx);

      return AnimatedPadding(
        duration: const Duration(milliseconds: 180),
        curve: Curves.easeOut,
        padding: EdgeInsets.only(bottom: media.viewInsets.bottom),
        child: Align(
          alignment: Alignment.bottomCenter,
          child: ConstrainedBox(
            constraints: BoxConstraints(
              maxHeight: media.size.height * maxHeightFraction,
            ),
            child: ClipRRect(
              borderRadius: const BorderRadius.vertical(
                top: Radius.circular(26),
              ),
              child: Container(
                width: double.infinity,
                color: sheetBg,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Padding(
                      padding: const EdgeInsets.only(top: 9, bottom: 4),
                      child: Container(
                        width: 36,
                        height: 5,
                        decoration: BoxDecoration(
                          color: grabberCol,
                          borderRadius: BorderRadius.circular(999),
                        ),
                      ),
                    ),
                    Flexible(child: builder(ctx)),
                  ],
                ),
              ),
            ),
          ),
        ),
      );
    },
  );
}

/// Standard iOS bottom sheet header row with title, optional subtitle, and close button.
class HigSheetHeader extends StatelessWidget {
  final String title;
  final String? subtitle;
  final String closeLabel;
  final VoidCallback? onClose;

  const HigSheetHeader({
    super.key,
    required this.title,
    this.subtitle,
    this.closeLabel = 'Done',
    this.onClose,
  });

  @override
  Widget build(BuildContext context) {
    final blue = HigColors.resolve(HigColors.blue, context);
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(18, 6, 12, 12),
          child: Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(title, style: HigTypography.headline(context)),
                    if (subtitle != null && subtitle!.isNotEmpty) ...[
                      const SizedBox(height: 2),
                      Text(
                        subtitle!,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: HigTypography.caption(context),
                      ),
                    ],
                  ],
                ),
              ),
              CupertinoButton(
                padding:
                    const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                minimumSize: const Size(36, 36),
                onPressed: onClose ?? () => Navigator.of(context).pop(),
                child: Text(
                  closeLabel,
                  style: TextStyle(
                    fontSize: 16,
                    fontWeight: FontWeight.w600,
                    color: blue,
                  ),
                ),
              ),
            ],
          ),
        ),
        const HigSeparator(),
      ],
    );
  }
}

/// Floating frosted-glass toast banner for quick non-blocking feedback.
class HigToastBanner extends StatelessWidget {
  final String message;
  final IconData icon;
  final Color? iconColor;

  const HigToastBanner({
    super.key,
    required this.message,
    this.icon = CupertinoIcons.checkmark_circle_fill,
    this.iconColor,
  });

  @override
  Widget build(BuildContext context) {
    final sep = HigColors.resolve(HigColors.separator, context);
    final col = iconColor ?? HigColors.resolve(HigColors.green, context);
    return HigGlassBar(
      borderRadius: BorderRadius.circular(16),
      border: Border.all(color: sep, width: 0.5),
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 11),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: 18, color: col),
          const SizedBox(width: 9),
          Flexible(
            child: Text(
              message,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: HigTypography.footnote(
                context,
                color: HigColors.resolve(HigColors.label, context),
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
