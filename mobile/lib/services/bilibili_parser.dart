class ParsedBilibiliShare {
  final String url;
  final String? title;
  final String rawText;

  const ParsedBilibiliShare({
    required this.url,
    required this.rawText,
    this.title,
  });
}

class BilibiliShareParser {
  static final RegExp _urlRegex = RegExp(
    r'https?://(?:www\.|m\.)?(?:bilibili\.com|b23\.tv|bilibili\.tv|bili2233\.cn)[^\s\u3000\]\)】》」]+',
    caseSensitive: false,
  );

  static final RegExp _bracketTitleRegex = RegExp(r'【([^】]{2,120})】');

  static bool isSupportedBilibiliUrl(String candidate) {
    return _urlRegex.hasMatch(candidate);
  }

  /// Parses a single Bilibili share string (including Chinese share text like
  /// `【标题】 https://b23.tv/xxxxxx` or `https://bili2233.cn/xxxx`).
  static ParsedBilibiliShare? parseSingle(String raw) {
    final trimmed = raw.trim();
    if (trimmed.isEmpty) return null;

    final match = _urlRegex.firstMatch(trimmed);
    if (match == null) return null;

    var url = match.group(0)!.trim();
    // Strip trailing punctuation sometimes appended by mobile share sheets
    url = url.replaceAll(RegExp(r'[.,;:!?]+$'), '');

    String? title;
    final bracketMatch = _bracketTitleRegex.firstMatch(trimmed);
    if (bracketMatch != null) {
      title = bracketMatch.group(1)?.trim();
    } else {
      final withoutUrl = trimmed.replaceFirst(url, '').trim();
      if (withoutUrl.length >= 2 && withoutUrl.length <= 120) {
        title = withoutUrl
            .replaceAll(RegExp(r'^[-–—:\s]+|[-–—:\s]+$'), '')
            .trim();
        if (title.isEmpty) title = null;
      }
    }

    return ParsedBilibiliShare(
      url: url,
      title: title,
      rawText: trimmed,
    );
  }

  /// Extracts all unique supported Bilibili URLs from multi-line text (Mass Upload).
  static List<String> parseBatchUrls(String raw) {
    final seen = <String>{};
    final out = <String>[];
    for (final line in raw.split(RegExp(r'\r?\n'))) {
      final parsed = parseSingle(line);
      if (parsed != null && seen.add(parsed.url)) {
        out.add(parsed.url);
      }
    }
    return out;
  }
}
