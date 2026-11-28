import 'package:flutter/cupertino.dart';

/// Apple Human Interface Guidelines (iOS 18) semantic color tokens.
/// Mirrors `docs/subflow_ios_mockup.html` in both Light and Dark appearances.
class HigColors {
  const HigColors._();

  // System Backgrounds
  static const CupertinoDynamicColor background =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xFFFFFFFF),
    darkColor: Color(0xFF000000),
  );

  static const CupertinoDynamicColor groupedBackground =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xFFF2F2F7),
    darkColor: Color(0xFF000000),
  );

  static const CupertinoDynamicColor secondaryBackground =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xFFFFFFFF),
    darkColor: Color(0xFF1C1C1E),
  );

  static const CupertinoDynamicColor tertiaryBackground =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xFFEFEFF4),
    darkColor: Color(0xFF2C2C2E),
  );

  // Sheet Surfaces
  static const CupertinoDynamicColor sheetBackground =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xFFF2F2F7),
    darkColor: Color(0xFF1C1C1E),
  );

  static const CupertinoDynamicColor sheetCard =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xFFFFFFFF),
    darkColor: Color(0xFF2C2C2E),
  );

  // Translucent Frosted Glass Bars
  static const CupertinoDynamicColor glassBar =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xD1F9F9F9), // rgba(249, 249, 249, 0.82)
    darkColor: Color(0xD11C1C1E), // rgba(28, 28, 30, 0.82)
  );

  // System Fills
  static const CupertinoDynamicColor fillQuaternary =
      CupertinoDynamicColor.withBrightness(
    color: Color(0x14747480),
    darkColor: Color(0x2E767680),
  );

  static const CupertinoDynamicColor fillTertiary =
      CupertinoDynamicColor.withBrightness(
    color: Color(0x1F767680),
    darkColor: Color(0x3D767680),
  );

  static const CupertinoDynamicColor fillSecondary =
      CupertinoDynamicColor.withBrightness(
    color: Color(0x29787880),
    darkColor: Color(0x52787880),
  );

  // Labels
  static const CupertinoDynamicColor label =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xFF000000),
    darkColor: Color(0xFFFFFFFF),
  );

  static const CupertinoDynamicColor secondaryLabel =
      CupertinoDynamicColor.withBrightness(
    color: Color(0x9E3C3C43), // rgba(60, 60, 67, 0.62)
    darkColor: Color(0x9EEBEBF5), // rgba(235, 235, 245, 0.62)
  );

  static const CupertinoDynamicColor tertiaryLabel =
      CupertinoDynamicColor.withBrightness(
    color: Color(0x573C3C43),
    darkColor: Color(0x57EBEBF5),
  );

  // Hairline Separators
  static const CupertinoDynamicColor separator =
      CupertinoDynamicColor.withBrightness(
    color: Color(0x2E3C3C43),
    darkColor: Color(0xA6545458),
  );

  // Segmented Control
  static const CupertinoDynamicColor segmentTrack =
      CupertinoDynamicColor.withBrightness(
    color: Color(0x1F767680),
    darkColor: Color(0x3D767680),
  );

  static const CupertinoDynamicColor segmentThumb =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xFFFFFFFF),
    darkColor: Color(0xFF636366),
  );

  // iOS System Accents
  static const CupertinoDynamicColor blue =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xFF007AFF),
    darkColor: Color(0xFF0A84FF),
  );

  static const CupertinoDynamicColor blueTint =
      CupertinoDynamicColor.withBrightness(
    color: Color(0x1F007AFF),
    darkColor: Color(0x2E0A84FF),
  );

  static const CupertinoDynamicColor green =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xFF34C759),
    darkColor: Color(0xFF30D158),
  );

  static const CupertinoDynamicColor greenTint =
      CupertinoDynamicColor.withBrightness(
    color: Color(0x2434C759),
    darkColor: Color(0x2E30D158),
  );

  static const CupertinoDynamicColor indigo =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xFF5856D6),
    darkColor: Color(0xFF5E5CE6),
  );

  static const CupertinoDynamicColor indigoTint =
      CupertinoDynamicColor.withBrightness(
    color: Color(0x245856D6),
    darkColor: Color(0x335E5CE6),
  );

  static const CupertinoDynamicColor orange =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xFFFF9500),
    darkColor: Color(0xFFFF9F0A),
  );

  static const CupertinoDynamicColor orangeTint =
      CupertinoDynamicColor.withBrightness(
    color: Color(0x24FF9500),
    darkColor: Color(0x2EFF9F0A),
  );

  static const CupertinoDynamicColor red =
      CupertinoDynamicColor.withBrightness(
    color: Color(0xFFFF3B30),
    darkColor: Color(0xFFFF453A),
  );

  static const CupertinoDynamicColor redTint =
      CupertinoDynamicColor.withBrightness(
    color: Color(0x1FFF3B30),
    darkColor: Color(0x2EFF453A),
  );

  static const Color purple = Color(0xFFAF52DE);
  static const Color teal = Color(0xFF30B0C7);
  static const Color facebookBlue = Color(0xFF1877F2);
  static const Color youtubeRed = Color(0xFFFF0000);
  static const Color instagramPink = Color(0xFFE1306C);

  /// Resolve a dynamic color against the current [BuildContext].
  static Color resolve(CupertinoDynamicColor color, BuildContext context) =>
      CupertinoDynamicColor.resolve(color, context);
}
