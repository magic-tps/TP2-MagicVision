import 'package:flutter/material.dart';

/// Presentation tokens shared by the camera, sheets and dialogs.
abstract final class MagicVisionColors {
  static const background = Color(0xff080f19);
  static const surface = Color(0xff101e29);
  static const surfaceRaised = Color(0xff192a39);
  static const accent = Color(0xffa7f3d0);
  static const primary = Color(0xff68e9be);
  static const text = Color(0xffffffff);
  static const muted = Color(0xffb8c8d4);
  static const border = Color(0xff577b74);
  static const danger = Color(0xffffb4ab);
  static const onAccent = Color(0xff06291f);
}

abstract final class MagicVisionSpacing {
  static const xs = 4.0;
  static const sm = 8.0;
  static const md = 12.0;
  static const lg = 16.0;
  static const xl = 20.0;
  static const xxl = 24.0;
  static const section = 32.0;
}

abstract final class MagicVisionRadii {
  static const control = 20.0;
  static const card = 28.0;
  static const sheet = 32.0;
}

abstract final class MagicVisionMotion {
  static AnimationStyle? sheetStyle(BuildContext context) =>
      MediaQuery.maybeOf(context)?.disableAnimations == true
      ? AnimationStyle.noAnimation
      : null;

  static Duration duration(BuildContext context) =>
      MediaQuery.maybeOf(context)?.disableAnimations == true
      ? Duration.zero
      : const Duration(milliseconds: 200);
}

abstract final class MagicVisionTheme {
  static final ThemeData dark = _build();

  static ThemeData _build() {
    const scheme = ColorScheme.dark(
      primary: MagicVisionColors.primary,
      onPrimary: MagicVisionColors.onAccent,
      secondary: MagicVisionColors.accent,
      onSecondary: MagicVisionColors.onAccent,
      surface: MagicVisionColors.surface,
      onSurface: MagicVisionColors.text,
      error: MagicVisionColors.danger,
      onError: Color(0xff421c18),
      outline: MagicVisionColors.border,
      outlineVariant: Color(0xff304943),
    );
    final border = OutlineInputBorder(
      borderRadius: BorderRadius.circular(MagicVisionRadii.control),
      borderSide: const BorderSide(color: MagicVisionColors.border),
    );
    return ThemeData(
      useMaterial3: true,
      brightness: Brightness.dark,
      fontFamily: 'Roboto',
      colorScheme: scheme,
      scaffoldBackgroundColor: MagicVisionColors.background,
      canvasColor: MagicVisionColors.surface,
      textTheme:
          const TextTheme(
            headlineSmall: TextStyle(fontSize: 24, fontWeight: FontWeight.w700),
            titleLarge: TextStyle(fontSize: 22, fontWeight: FontWeight.w700),
            titleMedium: TextStyle(fontSize: 17, fontWeight: FontWeight.w600),
            bodyLarge: TextStyle(fontSize: 17, height: 1.45),
            bodyMedium: TextStyle(fontSize: 15, height: 1.45),
            bodySmall: TextStyle(fontSize: 13, height: 1.4),
            labelLarge: TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
          ).apply(
            fontFamily: 'Roboto',
            bodyColor: MagicVisionColors.text,
            displayColor: MagicVisionColors.text,
          ),
      iconTheme: const IconThemeData(color: MagicVisionColors.accent),
      dividerTheme: const DividerThemeData(
        color: Color(0xff304943),
        space: MagicVisionSpacing.xxl,
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          minimumSize: const Size(48, 54),
          padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 16),
          foregroundColor: MagicVisionColors.onAccent,
          backgroundColor: MagicVisionColors.primary,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(MagicVisionRadii.control),
          ),
          textStyle: const TextStyle(
            fontFamily: 'Roboto',
            fontSize: 16,
            fontWeight: FontWeight.w700,
          ),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          minimumSize: const Size(48, 54),
          padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 16),
          foregroundColor: MagicVisionColors.text,
          side: const BorderSide(color: MagicVisionColors.border),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(MagicVisionRadii.control),
          ),
          textStyle: const TextStyle(
            fontFamily: 'Roboto',
            fontSize: 16,
            fontWeight: FontWeight.w600,
          ),
        ),
      ),
      textButtonTheme: TextButtonThemeData(
        style: TextButton.styleFrom(
          minimumSize: const Size(48, 48),
          foregroundColor: MagicVisionColors.accent,
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
        ),
      ),
      iconButtonTheme: IconButtonThemeData(
        style: IconButton.styleFrom(
          minimumSize: const Size(48, 48),
          foregroundColor: MagicVisionColors.text,
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: MagicVisionColors.surfaceRaised,
        labelStyle: const TextStyle(color: MagicVisionColors.muted),
        helperStyle: const TextStyle(color: MagicVisionColors.muted),
        contentPadding: const EdgeInsets.all(16),
        border: border,
        enabledBorder: border,
        focusedBorder: border.copyWith(
          borderSide: const BorderSide(
            color: MagicVisionColors.primary,
            width: 2,
          ),
        ),
      ),
      bottomSheetTheme: const BottomSheetThemeData(
        backgroundColor: MagicVisionColors.surface,
        surfaceTintColor: Colors.transparent,
        modalBackgroundColor: MagicVisionColors.surface,
        dragHandleColor: MagicVisionColors.muted,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.vertical(
            top: Radius.circular(MagicVisionRadii.sheet),
          ),
        ),
      ),
      dialogTheme: DialogThemeData(
        backgroundColor: MagicVisionColors.surface,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(MagicVisionRadii.card),
          side: const BorderSide(color: MagicVisionColors.border),
        ),
      ),
      listTileTheme: const ListTileThemeData(
        contentPadding: EdgeInsets.symmetric(horizontal: 16, vertical: 4),
        textColor: MagicVisionColors.text,
        iconColor: MagicVisionColors.accent,
        minVerticalPadding: 12,
      ),
      expansionTileTheme: const ExpansionTileThemeData(
        textColor: MagicVisionColors.text,
        collapsedTextColor: MagicVisionColors.text,
        iconColor: MagicVisionColors.accent,
        collapsedIconColor: MagicVisionColors.muted,
        shape: Border(),
        collapsedShape: Border(),
      ),
      chipTheme: ChipThemeData(
        backgroundColor: MagicVisionColors.surfaceRaised,
        selectedColor: const Color(0xff234a3e),
        labelStyle: const TextStyle(color: MagicVisionColors.text),
        side: const BorderSide(color: MagicVisionColors.border),
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 10),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
      ),
      snackBarTheme: const SnackBarThemeData(
        backgroundColor: MagicVisionColors.surfaceRaised,
        contentTextStyle: TextStyle(
          color: MagicVisionColors.text,
          fontSize: 15,
        ),
        behavior: SnackBarBehavior.floating,
      ),
      progressIndicatorTheme: const ProgressIndicatorThemeData(
        color: MagicVisionColors.primary,
        linearTrackColor: MagicVisionColors.surfaceRaised,
      ),
      visualDensity: VisualDensity.standard,
      materialTapTargetSize: MaterialTapTargetSize.padded,
    );
  }
}

class MagicVisionSurface extends StatelessWidget {
  const MagicVisionSurface({
    super.key,
    required this.child,
    this.padding = const EdgeInsets.all(MagicVisionSpacing.xl),
    this.borderRadius = MagicVisionRadii.card,
    this.selected = false,
    this.color,
  });

  final Widget child;
  final EdgeInsetsGeometry padding;
  final double borderRadius;
  final bool selected;
  final Color? color;

  @override
  Widget build(BuildContext context) => Container(
    padding: padding,
    decoration: BoxDecoration(
      color: color ?? MagicVisionColors.surfaceRaised,
      borderRadius: BorderRadius.circular(borderRadius),
      border: Border.all(
        color: selected ? MagicVisionColors.accent : const Color(0xff35554f),
        width: selected ? 1.5 : 1,
      ),
    ),
    child: child,
  );
}

class MagicVisionIconBadge extends StatelessWidget {
  const MagicVisionIconBadge({super.key, required this.icon, this.size = 44});
  final IconData icon;
  final double size;

  @override
  Widget build(BuildContext context) => ExcludeSemantics(
    child: Container(
      width: size,
      height: size,
      decoration: BoxDecoration(
        color: const Color(0xff23423f),
        borderRadius: BorderRadius.circular(size * .29),
      ),
      child: Icon(icon, size: size * .54, color: MagicVisionColors.primary),
    ),
  );
}

class MagicVisionSheetHeader extends StatelessWidget {
  const MagicVisionSheetHeader({
    super.key,
    required this.title,
    this.subtitle,
    this.icon,
    this.trailing,
    this.onClose,
  });
  final String title;
  final String? subtitle;
  final IconData? icon;
  final Widget? trailing;
  final VoidCallback? onClose;

  @override
  Widget build(BuildContext context) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          if (icon != null) ...[
            MagicVisionIconBadge(icon: icon!),
            const SizedBox(width: MagicVisionSpacing.md),
          ],
          Expanded(
            child: Padding(
              padding: const EdgeInsets.symmetric(vertical: 8),
              child: Semantics(
                header: true,
                child: Text(
                  title,
                  style: Theme.of(context).textTheme.titleLarge,
                ),
              ),
            ),
          ),
          if (trailing != null) trailing!,
          IconButton(
            tooltip: 'Cerrar',
            onPressed: onClose ?? () => Navigator.maybePop(context),
            icon: const Icon(Icons.close_rounded),
          ),
        ],
      ),
      if (subtitle != null) ...[
        const SizedBox(height: MagicVisionSpacing.sm),
        Text(
          subtitle!,
          style: Theme.of(
            context,
          ).textTheme.bodyMedium?.copyWith(color: MagicVisionColors.muted),
        ),
      ],
      const SizedBox(height: MagicVisionSpacing.xxl),
    ],
  );
}

class MagicVisionSection extends StatelessWidget {
  const MagicVisionSection({
    super.key,
    required this.title,
    required this.children,
  });
  final String title;
  final List<Widget> children;

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.only(bottom: MagicVisionSpacing.xl),
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Padding(
          padding: const EdgeInsets.only(left: 4, bottom: 10),
          child: Semantics(
            header: true,
            child: Text(
              title,
              style: Theme.of(context).textTheme.titleMedium?.copyWith(
                color: MagicVisionColors.accent,
              ),
            ),
          ),
        ),
        MagicVisionSurface(
          padding: const EdgeInsets.symmetric(vertical: 8),
          borderRadius: MagicVisionRadii.control,
          child: Column(mainAxisSize: MainAxisSize.min, children: children),
        ),
      ],
    ),
  );
}

class MagicVisionNotice extends StatelessWidget {
  const MagicVisionNotice({
    super.key,
    required this.message,
    this.isError = false,
    this.liveRegion = false,
  });
  final String message;
  final bool isError;
  final bool liveRegion;

  @override
  Widget build(BuildContext context) => Semantics(
    liveRegion: liveRegion,
    child: Container(
      padding: const EdgeInsets.all(MagicVisionSpacing.lg),
      decoration: BoxDecoration(
        color: isError ? const Color(0xff372b2d) : const Color(0xff152d2c),
        borderRadius: BorderRadius.circular(MagicVisionRadii.control),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          ExcludeSemantics(
            child: Icon(
              isError
                  ? Icons.error_outline_rounded
                  : Icons.info_outline_rounded,
              color: isError
                  ? MagicVisionColors.danger
                  : MagicVisionColors.accent,
              size: 22,
            ),
          ),
          const SizedBox(width: MagicVisionSpacing.md),
          Expanded(
            child: Text(
              message,
              style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                color: isError
                    ? MagicVisionColors.danger
                    : MagicVisionColors.muted,
              ),
            ),
          ),
        ],
      ),
    ),
  );
}
