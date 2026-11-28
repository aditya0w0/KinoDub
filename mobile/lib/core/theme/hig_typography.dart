import 'package:flutter/cupertino.dart';
import 'hig_colors.dart';

/// Apple Human Interface Guidelines (iOS 18) typography scale.
class HigTypography {
  const HigTypography._();

  static const List<FontFeature> tabularFeatures = [
    FontFeature.tabularFigures(),
  ];

  static TextStyle largeTitle(BuildContext context, {Color? color}) =>
      TextStyle(
        fontSize: 34,
        height: 41 / 34,
        fontWeight: FontWeight.w700,
        letterSpacing: -0.85,
        color: color ?? HigColors.resolve(HigColors.label, context),
      );

  static TextStyle title2(
    BuildContext context, {
    Color? color,
    bool tabular = false,
  }) =>
      TextStyle(
        fontSize: 22,
        height: 28 / 22,
        fontWeight: FontWeight.w700,
        letterSpacing: -0.44,
        color: color ?? HigColors.resolve(HigColors.label, context),
        fontFeatures: tabular ? tabularFeatures : null,
      );

  static TextStyle title3(BuildContext context, {Color? color}) => TextStyle(
        fontSize: 20,
        height: 25 / 20,
        fontWeight: FontWeight.w600,
        letterSpacing: -0.3,
        color: color ?? HigColors.resolve(HigColors.label, context),
      );

  static TextStyle headline(
    BuildContext context, {
    Color? color,
    bool tabular = false,
  }) =>
      TextStyle(
        fontSize: 17,
        height: 22 / 17,
        fontWeight: FontWeight.w600,
        letterSpacing: -0.26,
        color: color ?? HigColors.resolve(HigColors.label, context),
        fontFeatures: tabular ? tabularFeatures : null,
      );

  static TextStyle body(BuildContext context, {Color? color}) => TextStyle(
        fontSize: 17,
        height: 22 / 17,
        fontWeight: FontWeight.w400,
        letterSpacing: -0.26,
        color: color ?? HigColors.resolve(HigColors.label, context),
      );

  static TextStyle subhead(
    BuildContext context, {
    Color? color,
    FontWeight fontWeight = FontWeight.w400,
  }) =>
      TextStyle(
        fontSize: 15,
        height: 20 / 15,
        fontWeight: fontWeight,
        letterSpacing: -0.15,
        color: color ?? HigColors.resolve(HigColors.label, context),
      );

  static TextStyle footnote(
    BuildContext context, {
    Color? color,
    FontWeight fontWeight = FontWeight.w400,
    bool tabular = false,
  }) =>
      TextStyle(
        fontSize: 13,
        height: 18 / 13,
        fontWeight: fontWeight,
        letterSpacing: -0.06,
        fontFeatures: tabular ? tabularFeatures : null,
        color: color ?? HigColors.resolve(HigColors.secondaryLabel, context),
      );

  static TextStyle caption(
    BuildContext context, {
    Color? color,
    FontWeight fontWeight = FontWeight.w500,
    bool tabular = false,
  }) =>
      TextStyle(
        fontSize: 12,
        height: 16 / 12,
        fontWeight: fontWeight,
        fontFeatures: tabular ? tabularFeatures : null,
        color: color ?? HigColors.resolve(HigColors.secondaryLabel, context),
      );

  static TextStyle caption2(
    BuildContext context, {
    Color? color,
    FontWeight fontWeight = FontWeight.w600,
    bool tabular = false,
  }) =>
      TextStyle(
        fontSize: 11,
        height: 13 / 11,
        fontWeight: fontWeight,
        fontFeatures: tabular ? tabularFeatures : null,
        color: color ?? HigColors.resolve(HigColors.secondaryLabel, context),
      );

  static TextStyle sectionHeader(BuildContext context) => TextStyle(
        fontSize: 12,
        height: 16 / 12,
        fontWeight: FontWeight.w600,
        letterSpacing: 0.4,
        color: HigColors.resolve(HigColors.secondaryLabel, context),
      );
}
