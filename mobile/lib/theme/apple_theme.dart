import 'package:flutter/cupertino.dart';
import '../core/theme/hig_colors.dart';

/// Backward-compatible color aliases mapped to Apple HIG (iOS 18) tokens
/// in [HigColors], so existing screens inherit iOS 18 Light/Dark surfaces.
class AppleColors {
  static const CupertinoDynamicColor background = HigColors.groupedBackground;
  static const CupertinoDynamicColor surface = HigColors.secondaryBackground;
  static const CupertinoDynamicColor surfaceSecondary =
      HigColors.tertiaryBackground;
  static const CupertinoDynamicColor barBackground = HigColors.glassBar;
  static const CupertinoDynamicColor label = HigColors.label;
  static const CupertinoDynamicColor secondaryLabel = HigColors.secondaryLabel;
  static const CupertinoDynamicColor separator = HigColors.separator;

  static const CupertinoDynamicColor accent = HigColors.blue;
  static const CupertinoDynamicColor accentTint = HigColors.blueTint;
  static const Color primaryButtonFill = Color(0xFF007AFF);

  static const CupertinoDynamicColor statusActive = HigColors.blue;
  static const CupertinoDynamicColor statusSuccess = HigColors.green;
  static const CupertinoDynamicColor statusSuccessTint = HigColors.greenTint;
  static const CupertinoDynamicColor statusWarning = HigColors.orange;
  static const CupertinoDynamicColor statusWarningTint = HigColors.orangeTint;
  static const CupertinoDynamicColor statusError = HigColors.red;
  static const CupertinoDynamicColor statusErrorTint = HigColors.redTint;
}
