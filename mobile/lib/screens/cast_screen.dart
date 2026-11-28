import 'package:flutter/cupertino.dart';
import 'package:flutter/services.dart';
import '../core/theme/hig_colors.dart';
import '../core/theme/hig_typography.dart';
import '../core/widgets/hig_components.dart';
import '../models/pipe_models.dart';

/// Tab 2: Apple HIG (iOS 18) Cast & Persistent Voice Registry.
/// Restyled with inset-grouped cards, gradient avatar badges, swipe-to-delete,
/// and native iOS bottom sheets for creating & editing character voice profiles.
class CastScreen extends StatelessWidget {
  final List<CharacterRecord> characters;
  final Future<void> Function() onRefresh;
  final Future<void> Function(
    String displayName,
    String speakingStyle,
    String notes,
  )? onCreateCharacter;
  final Future<void> Function(
    String id,
    String displayName,
    String speakingStyle,
    String notes,
  ) onUpdateCharacter;
  final Future<void> Function(String id)? onDeleteCharacter;

  const CastScreen({
    super.key,
    required this.characters,
    required this.onRefresh,
    required this.onUpdateCharacter,
    this.onCreateCharacter,
    this.onDeleteCharacter,
  });

  List<Color> _avatarGradient(String seed) {
    const palettes = [
      [Color(0xFF007AFF), Color(0xFF5856D6)],
      [Color(0xFF5856D6), Color(0xFFAF52DE)],
      [Color(0xFF34C759), Color(0xFF30B0C7)],
      [Color(0xFFFF9500), Color(0xFFFF3B30)],
    ];
    return palettes[seed.hashCode.abs() % palettes.length];
  }

  Future<void> _openCharacterSheet(
    BuildContext context, {
    CharacterRecord? existing,
  }) async {
    final nameCtrl = TextEditingController(text: existing?.displayName ?? '');
    final styleCtrl =
        TextEditingController(text: existing?.speakingStyle ?? '');
    final notesCtrl = TextEditingController(text: existing?.notes ?? '');

    final saved = await showHigBottomSheet<bool>(
      context: context,
      maxHeightFraction: 0.72,
      builder: (ctx) {
        final sheetCard = HigColors.resolve(HigColors.sheetCard, ctx);
        final secCol = HigColors.resolve(HigColors.secondaryLabel, ctx);
        final sepCol = HigColors.resolve(HigColors.separator, ctx);
        final red = HigColors.resolve(HigColors.red, ctx);

        return Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            HigSheetHeader(
              title: existing == null ? 'New Character' : 'Edit Character',
              subtitle: existing == null
                  ? 'Add a persistent voice profile for drama dubbing'
                  : '${existing.referenceCount} voice ref(s) · ${existing.voiceProfileCount} profile(s)',
              closeLabel: 'Cancel',
            ),
            Flexible(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(16, 14, 16, 24),
                child: SafeArea(
                  top: false,
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'DISPLAY NAME',
                        style: HigTypography.caption2(
                          ctx,
                          color: secCol,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 6),
                      CupertinoTextField(
                        controller: nameCtrl,
                        placeholder: 'e.g. Lin Wan, Elder Chen',
                        autofocus: existing == null,
                        padding: const EdgeInsets.all(12),
                        decoration: BoxDecoration(
                          color: sheetCard,
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(
                            color: sepCol.withValues(alpha: 0.55),
                            width: 0.5,
                          ),
                        ),
                      ),
                      const SizedBox(height: 12),
                      Text(
                        'SPEAKING STYLE',
                        style: HigTypography.caption2(
                          ctx,
                          color: secCol,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 6),
                      CupertinoTextField(
                        controller: styleCtrl,
                        placeholder: 'e.g. Calm female lead, stern martial master',
                        padding: const EdgeInsets.all(12),
                        decoration: BoxDecoration(
                          color: sheetCard,
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(
                            color: sepCol.withValues(alpha: 0.55),
                            width: 0.5,
                          ),
                        ),
                      ),
                      const SizedBox(height: 12),
                      Text(
                        'DUBBING NOTES',
                        style: HigTypography.caption2(
                          ctx,
                          color: secCol,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 6),
                      CupertinoTextField(
                        controller: notesCtrl,
                        placeholder: 'Pronunciation, emotion cues, honorifics...',
                        maxLines: 3,
                        minLines: 2,
                        padding: const EdgeInsets.all(12),
                        decoration: BoxDecoration(
                          color: sheetCard,
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(
                            color: sepCol.withValues(alpha: 0.55),
                            width: 0.5,
                          ),
                        ),
                      ),
                      const SizedBox(height: 18),
                      HigPrimaryButton(
                        label: existing == null
                            ? 'Create Character'
                            : 'Save Changes',
                        icon: CupertinoIcons.checkmark_alt,
                        onPressed: () {
                          if (nameCtrl.text.trim().isEmpty) return;
                          Navigator.of(ctx).pop(true);
                        },
                      ),
                      if (existing != null && onDeleteCharacter != null) ...[
                        const SizedBox(height: 8),
                        Center(
                          child: CupertinoButton(
                            onPressed: () async {
                              Navigator.of(ctx).pop(false);
                              await _confirmDelete(context, existing);
                            },
                            child: Text(
                              'Delete Character',
                              style: TextStyle(
                                fontSize: 14,
                                fontWeight: FontWeight.w600,
                                color: red,
                              ),
                            ),
                          ),
                        ),
                      ],
                    ],
                  ),
                ),
              ),
            ),
          ],
        );
      },
    );

    final name = nameCtrl.text.trim();
    final style = styleCtrl.text.trim();
    final notes = notesCtrl.text.trim();
    nameCtrl.dispose();
    styleCtrl.dispose();
    notesCtrl.dispose();

    if (saved == true && name.isNotEmpty) {
      HapticFeedback.lightImpact();
      if (existing == null) {
        await onCreateCharacter?.call(name, style, notes);
      } else {
        await onUpdateCharacter(existing.id, name, style, notes);
      }
    }
  }

  Future<bool> _confirmDelete(BuildContext context, CharacterRecord c) async {
    HapticFeedback.mediumImpact();
    final ok = await showCupertinoDialog<bool>(
      context: context,
      builder: (ctx) => CupertinoAlertDialog(
        title: Text('Delete ${c.displayName}?'),
        content: const Text(
          'This removes the character and its saved voice reference clips from Pipe PC.',
        ),
        actions: [
          CupertinoDialogAction(
            onPressed: () => Navigator.of(ctx).pop(false),
            child: const Text('Cancel'),
          ),
          CupertinoDialogAction(
            isDestructiveAction: true,
            onPressed: () => Navigator.of(ctx).pop(true),
            child: const Text('Delete'),
          ),
        ],
      ),
    );
    if (ok == true) {
      await onDeleteCharacter?.call(c.id);
      return true;
    }
    return false;
  }

  @override
  Widget build(BuildContext context) {
    final bg = HigColors.resolve(HigColors.groupedBackground, context);
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final tertCol = HigColors.resolve(HigColors.tertiaryLabel, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final blueTint = HigColors.resolve(HigColors.blueTint, context);
    final indigo = HigColors.resolve(HigColors.indigo, context);
    final indigoTint = HigColors.resolve(HigColors.indigoTint, context);
    final red = HigColors.resolve(HigColors.red, context);

    return CupertinoPageScaffold(
      backgroundColor: bg,
      child: CustomScrollView(
        physics: const BouncingScrollPhysics(
          parent: AlwaysScrollableScrollPhysics(),
        ),
        slivers: [
          CupertinoSliverNavigationBar(
            largeTitle: const Text('Cast'),
            backgroundColor: HigColors.resolve(HigColors.glassBar, context),
            border: Border(
              bottom: BorderSide(
                color: HigColors.resolve(HigColors.separator, context)
                    .withValues(alpha: 0.45),
                width: 0.5,
              ),
            ),
            trailing: onCreateCharacter != null
                ? CupertinoButton(
                    padding: EdgeInsets.zero,
                    minimumSize: const Size(36, 36),
                    onPressed: () => _openCharacterSheet(context),
                    child: Icon(
                      CupertinoIcons.plus_circle_fill,
                      size: 24,
                      color: blue,
                    ),
                  )
                : null,
          ),
          CupertinoSliverRefreshControl(onRefresh: onRefresh),
          SliverPadding(
            padding: const EdgeInsets.fromLTRB(16, 12, 16, 114),
            sliver: SliverList(
              delegate: SliverChildListDelegate([
                if (characters.isEmpty)
                  HigInsetCard(
                    radius: 18,
                    padding: const EdgeInsets.symmetric(
                      horizontal: 20,
                      vertical: 34,
                    ),
                    child: Column(
                      children: [
                        Container(
                          width: 52,
                          height: 52,
                          decoration: BoxDecoration(
                            color: indigoTint,
                            borderRadius: BorderRadius.circular(15),
                          ),
                          child: Icon(
                            CupertinoIcons.person_2_fill,
                            size: 25,
                            color: indigo,
                          ),
                        ),
                        const SizedBox(height: 12),
                        Text(
                          'No Cast voices yet',
                          style: HigTypography.headline(
                            context,
                            color: labelCol,
                          ),
                        ),
                        const SizedBox(height: 4),
                        Text(
                          'Run an episode in Dracin Dub mode to auto-extract persistent character voices, or tap + to add one manually.',
                          textAlign: TextAlign.center,
                          style: HigTypography.footnote(context, color: secCol),
                        ),
                      ],
                    ),
                  )
                else ...[
                  Padding(
                    padding: const EdgeInsets.only(left: 4, bottom: 8),
                    child: Text(
                      'VOICE REGISTRY (${characters.length})',
                      style: HigTypography.caption2(
                        context,
                        color: secCol,
                        fontWeight: FontWeight.w700,
                        tabular: true,
                      ).copyWith(letterSpacing: 0.4),
                    ),
                  ),
                  HigInsetCard(
                    radius: 16,
                    child: Column(
                      children: [
                        for (int i = 0; i < characters.length; i++) ...[
                          if (i > 0) const HigSeparator(indent: 66),
                          Builder(
                            builder: (ctx) {
                              final c = characters[i];
                              final grad = _avatarGradient(c.displayName);
                              final row = HigTapScale(
                                onTap: () => _openCharacterSheet(
                                  context,
                                  existing: c,
                                ),
                                pressedScale: 0.985,
                                child: Padding(
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 14,
                                    vertical: 12,
                                  ),
                                  child: Row(
                                    children: [
                                      Container(
                                        width: 42,
                                        height: 42,
                                        alignment: Alignment.center,
                                        decoration: BoxDecoration(
                                          borderRadius:
                                              BorderRadius.circular(12),
                                          gradient: LinearGradient(
                                            begin: Alignment.topLeft,
                                            end: Alignment.bottomRight,
                                            colors: grad,
                                          ),
                                        ),
                                        child: Text(
                                          c.displayName.isNotEmpty
                                              ? c.displayName.characters.first
                                                  .toUpperCase()
                                              : '?',
                                          style: const TextStyle(
                                            fontSize: 17,
                                            fontWeight: FontWeight.w700,
                                            color: CupertinoColors.white,
                                          ),
                                        ),
                                      ),
                                      const SizedBox(width: 12),
                                      Expanded(
                                        child: Column(
                                          crossAxisAlignment:
                                              CrossAxisAlignment.start,
                                          children: [
                                            Text(
                                              c.displayName,
                                              maxLines: 1,
                                              overflow: TextOverflow.ellipsis,
                                              style: HigTypography.subhead(
                                                context,
                                                color: labelCol,
                                                fontWeight: FontWeight.w600,
                                              ),
                                            ),
                                            const SizedBox(height: 3),
                                            Wrap(
                                              spacing: 6,
                                              runSpacing: 4,
                                              children: [
                                                HigPillBadge(
                                                  label:
                                                      '${c.referenceCount} ref${c.referenceCount == 1 ? '' : 's'}',
                                                  foreground: blue,
                                                  background: blueTint,
                                                  fontSize: 10,
                                                  padding: const EdgeInsets
                                                      .symmetric(
                                                    horizontal: 7,
                                                    vertical: 2,
                                                  ),
                                                ),
                                                if (c.speakingStyle.isNotEmpty)
                                                  Text(
                                                    c.speakingStyle,
                                                    maxLines: 1,
                                                    overflow:
                                                        TextOverflow.ellipsis,
                                                    style:
                                                        HigTypography.caption(
                                                      context,
                                                      color: secCol,
                                                    ),
                                                  ),
                                              ],
                                            ),
                                          ],
                                        ),
                                      ),
                                      const SizedBox(width: 6),
                                      Icon(
                                        CupertinoIcons.chevron_right,
                                        size: 15,
                                        color: tertCol,
                                      ),
                                    ],
                                  ),
                                ),
                              );

                              if (onDeleteCharacter == null) return row;
                              return Dismissible(
                                key: ValueKey('char_${c.id}'),
                                direction: DismissDirection.endToStart,
                                confirmDismiss: (_) =>
                                    _confirmDelete(context, c),
                                background: Container(
                                  alignment: Alignment.centerRight,
                                  padding: const EdgeInsets.only(right: 20),
                                  color: red,
                                  child: const Icon(
                                    CupertinoIcons.trash_fill,
                                    color: CupertinoColors.white,
                                    size: 20,
                                  ),
                                ),
                                child: row,
                              );
                            },
                          ),
                        ],
                      ],
                    ),
                  ),
                ],
              ]),
            ),
          ),
        ],
      ),
    );
  }
}
