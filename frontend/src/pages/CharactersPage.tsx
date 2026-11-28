import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  Check,
  CheckCircle2,
  GitMerge,
  Loader2,
  Mic,
  Plus,
  RefreshCw,
  Save,
  Search,
  Trash2,
  Users,
  Volume2,
} from "lucide-react";
import { api } from "../api";
import { TTS_ENGINE_OPTIONS } from "../types";
import type { CharacterRecord, DuplicateCharacterPair } from "../types";

function formatShortDate(iso: string): string {
  try {
    const d = new Date(iso);
    if (!Number.isNaN(d.getTime())) {
      return d.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
    }
  } catch {
    // ignore invalid date
  }
  return iso.slice(0, 10);
}

interface CharacterCardProps {
  character: CharacterRecord;
  onUpdated: (updated: CharacterRecord) => void;
  onDeleted: (id: string) => void;
  onError: (msg: string) => void;
  onStatus: (msg: string) => void;
}

function CharacterCard({
  character,
  onUpdated,
  onDeleted,
  onError,
  onStatus,
}: CharacterCardProps) {
  const [displayName, setDisplayName] = useState(character.display_name);
  const [speakingStyle, setSpeakingStyle] = useState(character.speaking_style || "");
  const [language, setLanguage] = useState(character.language || "zh");
  const [notes, setNotes] = useState(character.notes || "");
  const [savingMeta, setSavingMeta] = useState(false);
  const [deleting, setDeleting] = useState(false);

  const defaultProfile = character.voice_profiles[0];
  const [vpOpen, setVpOpen] = useState(Boolean(defaultProfile));
  const [vpModel, setVpModel] = useState(defaultProfile?.tts_model || "qwen3-tts-0.6b");
  const [vpLang, setVpLang] = useState(defaultProfile?.language || "id");
  const [vpRefId, setVpRefId] = useState(
    defaultProfile?.reference_id || character.references[0]?.id || "",
  );
  const [vpNotes, setVpNotes] = useState(defaultProfile?.notes || "");
  const [savingVp, setSavingVp] = useState(false);

  useEffect(() => {
    setDisplayName(character.display_name);
    setSpeakingStyle(character.speaking_style || "");
    setLanguage(character.language || "zh");
    setNotes(character.notes || "");
    const vp = character.voice_profiles[0];
    if (vp) {
      setVpModel(vp.tts_model || "qwen3-tts-0.6b");
      setVpLang(vp.language || "id");
      setVpRefId(vp.reference_id || character.references[0]?.id || "");
      setVpNotes(vp.notes || "");
    } else if (character.references[0]?.id && !vpRefId) {
      setVpRefId(character.references[0].id);
    }
  }, [character, vpRefId]);

  const metaDirty =
    displayName.trim() !== character.display_name ||
    speakingStyle.trim() !== (character.speaking_style || "") ||
    language !== (character.language || "zh") ||
    notes.trim() !== (character.notes || "");

  const embeddingVersions = useMemo(() => {
    const set = new Set<string>();
    for (const emb of character.embeddings) {
      set.add(`${emb.embedding_model} · ${emb.embedding_version}`);
    }
    return Array.from(set);
  }, [character.embeddings]);

  async function handleSaveMeta() {
    if (!displayName.trim()) return;
    setSavingMeta(true);
    try {
      const res = await api.updateCharacter(character.id, {
        display_name: displayName.trim(),
        speaking_style: speakingStyle.trim(),
        language,
        notes: notes.trim(),
      });
      onUpdated(res.character);
      onStatus(`Saved ${res.character.display_name}.`);
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to update character.");
    } finally {
      setSavingMeta(false);
    }
  }

  async function handleSaveVoiceProfile() {
    setSavingVp(true);
    try {
      const selectedRef = character.references.find((r) => r.id === vpRefId) || null;
      await api.upsertVoiceProfile(character.id, {
        tts_model: vpModel,
        language: vpLang,
        reference_id: selectedRef?.id ?? null,
        reference_audio_path: selectedRef?.audio_path ?? null,
        notes: vpNotes.trim(),
      });
      const refreshed = await api.listCharacters();
      const updated = refreshed.characters.find((c) => c.id === character.id);
      if (updated) onUpdated(updated);
      onStatus(`Updated voice profile for ${character.display_name}.`);
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to save voice profile.");
    } finally {
      setSavingVp(false);
    }
  }

  async function handleDelete() {
    setDeleting(true);
    try {
      await api.deleteCharacter(character.id);
      onDeleted(character.id);
      onStatus(`Deleted ${character.display_name}.`);
    } catch (err) {
      onError(err instanceof Error ? err.message : "Failed to delete character.");
    } finally {
      setDeleting(false);
    }
  }

  return (
    <article className="apple-card p-4 sm:p-5 space-y-4">
      {/* Header: Editable Name + Badges + Save/Delete */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1 space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <label htmlFor={`char-name-${character.id}`} className="sr-only">
              Character display name
            </label>
            <input
              id={`char-name-${character.id}`}
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              className="apple-input min-h-[38px] max-w-xs px-3 text-sm font-semibold"
              placeholder="Character name"
            />
            <select
              aria-label={`Language for ${character.display_name}`}
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              className="apple-input min-h-[38px] px-2.5 text-xs font-medium"
            >
              <option value="zh">zh (Source)</option>
              <option value="id">id (Indonesian)</option>
              <option value="en">en (English)</option>
            </select>
            <span className="rounded-full bg-[var(--pill-bg)] px-2.5 py-1 text-[11px] text-[var(--ink-muted)] mono">
              {character.embeddings.length} emb{character.embeddings.length === 1 ? "" : "s"}
            </span>
            {embeddingVersions.map((ver) => (
              <span
                key={ver}
                className="rounded-full bg-[var(--accent-soft)] px-2.5 py-1 text-[11px] font-medium text-[var(--accent-ink)] mono"
              >
                {ver}
              </span>
            ))}
          </div>

          <div className="text-[11px] text-[var(--ink-muted)] mono">
            ID: {character.id} · Created {formatShortDate(character.created_at)}
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            disabled={!metaDirty || savingMeta || !displayName.trim()}
            onClick={handleSaveMeta}
            className={`inline-flex min-h-[36px] items-center gap-1.5 px-3.5 text-xs disabled:opacity-40 ${
              metaDirty ? "apple-cta" : "apple-pill"
            }`}
          >
            {savingMeta ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Save className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span>Save</span>
          </button>

          <button
            type="button"
            disabled={deleting}
            onClick={handleDelete}
            aria-label={`Delete character ${character.display_name}`}
            className="btn-danger flex h-9 w-9 items-center justify-center disabled:opacity-40"
          >
            {deleting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      {/* Style & Notes */}
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
        <div>
          <label
            htmlFor={`char-style-${character.id}`}
            className="mb-1 block text-[11px] font-medium text-[var(--ink-muted)]"
          >
            Speaking Style
          </label>
          <input
            id={`char-style-${character.id}`}
            value={speakingStyle}
            onChange={(e) => setSpeakingStyle(e.target.value)}
            placeholder="e.g. Calm, authoritative, low pitch"
            className="apple-input min-h-[38px] w-full px-3 text-xs"
          />
        </div>
        <div>
          <label
            htmlFor={`char-notes-${character.id}`}
            className="mb-1 block text-[11px] font-medium text-[var(--ink-muted)]"
          >
            Notes
          </label>
          <input
            id={`char-notes-${character.id}`}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Optional actor / role notes"
            className="apple-input min-h-[38px] w-full px-3 text-xs"
          />
        </div>
      </div>

      {/* Reference Audio Clips */}
      <div className="space-y-2 rounded-[14px] bg-[var(--surface-2)]/70 p-3">
        <div className="flex items-center justify-between gap-2 text-xs">
          <span className="inline-flex items-center gap-1.5 font-semibold">
            <Volume2 className="h-3.5 w-3.5 text-[var(--accent-ink)]" aria-hidden="true" />
            Reference Audio Clips ({character.references.length})
          </span>
        </div>

        {character.references.length === 0 ? (
          <p className="text-xs text-[var(--ink-muted)]">
            No reference clips yet. Assign an episode speaker to this character in the Editor to save clean voice clips.
          </p>
        ) : (
          <div className="space-y-2">
            {character.references.map((ref) => (
              <div
                key={ref.id}
                className="flex flex-col gap-2 rounded-[12px] bg-[var(--surface)] p-2.5 sm:flex-row sm:items-center sm:justify-between"
              >
                <div className="min-w-0 space-y-0.5 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-[var(--pill-bg)] px-2 py-0.5 text-[10px] font-medium uppercase">
                      {ref.source_type}
                    </span>
                    <span className="mono text-[11px] text-[var(--ink-muted)]">
                      {ref.duration_sec.toFixed(1)}s · SNR {ref.snr_db.toFixed(1)} dB · Q{" "}
                      {Math.round(ref.quality_score * 100)}%
                    </span>
                  </div>
                  {ref.transcript && (
                    <p className="truncate text-[11px] text-[var(--ink-muted)]">{ref.transcript}</p>
                  )}
                </div>
                <audio
                  controls
                  preload="none"
                  src={api.referenceAudioUrl(ref.id)}
                  className="h-8 w-full sm:w-64 shrink-0"
                />
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Voice Profile Config */}
      <div className="rounded-[14px] bg-[var(--surface-2)]/70 p-3 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <button
            type="button"
            aria-expanded={vpOpen}
            onClick={() => setVpOpen((v) => !v)}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--ink)] hover:text-[var(--accent-ink)]"
          >
            <Mic className="h-3.5 w-3.5 text-[var(--accent-ink)]" aria-hidden="true" />
            <span>
              Voice Profile Config
              {defaultProfile ? ` (${defaultProfile.tts_model} · ${defaultProfile.language})` : ""}
            </span>
          </button>
          <button
            type="button"
            onClick={() => setVpOpen((v) => !v)}
            className="apple-pill min-h-[28px] px-2.5 text-[11px]"
          >
            {vpOpen ? "Hide" : "Configure"}
          </button>
        </div>

        {vpOpen && (
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-12 sm:items-end">
            <div className="sm:col-span-4">
              <label
                htmlFor={`vp-model-${character.id}`}
                className="mb-1 block text-[11px] font-medium text-[var(--ink-muted)]"
              >
                TTS Model
              </label>
              <select
                id={`vp-model-${character.id}`}
                value={vpModel}
                onChange={(e) => setVpModel(e.target.value)}
                className="apple-input min-h-[38px] w-full px-2.5 text-xs"
              >
                {TTS_ENGINE_OPTIONS.map((opt) => (
                  <option key={opt.key} value={opt.key}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="sm:col-span-2">
              <label
                htmlFor={`vp-lang-${character.id}`}
                className="mb-1 block text-[11px] font-medium text-[var(--ink-muted)]"
              >
                Dub Language
              </label>
              <select
                id={`vp-lang-${character.id}`}
                value={vpLang}
                onChange={(e) => setVpLang(e.target.value)}
                className="apple-input min-h-[38px] w-full px-2.5 text-xs"
              >
                <option value="id">Indonesian (id)</option>
                <option value="en">English (en)</option>
              </select>
            </div>

            <div className="sm:col-span-4">
              <label
                htmlFor={`vp-ref-${character.id}`}
                className="mb-1 block text-[11px] font-medium text-[var(--ink-muted)]"
              >
                Reference Clip
              </label>
              <select
                id={`vp-ref-${character.id}`}
                value={vpRefId}
                onChange={(e) => setVpRefId(e.target.value)}
                className="apple-input min-h-[38px] w-full px-2.5 text-xs"
              >
                <option value="">Auto (Highest Quality)</option>
                {character.references.map((r, idx) => (
                  <option key={r.id} value={r.id}>
                    Clip #{idx + 1} · {r.duration_sec.toFixed(1)}s ({r.source_type})
                  </option>
                ))}
              </select>
            </div>

            <div className="sm:col-span-2">
              <button
                type="button"
                disabled={savingVp}
                onClick={handleSaveVoiceProfile}
                className="apple-cta inline-flex min-h-[38px] w-full items-center justify-center gap-1.5 px-3 text-xs disabled:opacity-45"
              >
                {savingVp ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <Check className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                <span>Save Voice</span>
              </button>
            </div>

            <div className="sm:col-span-12">
              <label
                htmlFor={`vp-notes-${character.id}`}
                className="mb-1 block text-[11px] font-medium text-[var(--ink-muted)]"
              >
                TTS Conditioning / Voice Notes
              </label>
              <input
                id={`vp-notes-${character.id}`}
                value={vpNotes}
                onChange={(e) => setVpNotes(e.target.value)}
                placeholder="Optional style prompt or voice conditioning notes"
                className="apple-input min-h-[36px] w-full px-3 text-xs"
              />
            </div>
          </div>
        )}
      </div>
    </article>
  );
}

export function CharactersPage() {
  const [characters, setCharacters] = useState<CharacterRecord[]>([]);
  const [duplicates, setDuplicates] = useState<DuplicateCharacterPair[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const [displayName, setDisplayName] = useState("");
  const [speakingStyle, setSpeakingStyle] = useState("");
  const [language, setLanguage] = useState("zh");
  const [notes, setNotes] = useState("");
  const [creating, setCreating] = useState(false);

  const [mergingKey, setMergingKey] = useState<string | null>(null);
  const [query, setQuery] = useState("");

  const load = useCallback(async () => {
    setError(null);
    try {
      const res = await api.listCharacters();
      setCharacters(res.characters || []);
      setDuplicates(res.duplicates || []);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load characters.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  async function handleCreate(e: React.FormEvent) {
    e.preventDefault();
    if (!displayName.trim()) return;
    setCreating(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await api.createCharacter({
        display_name: displayName.trim(),
        speaking_style: speakingStyle.trim(),
        language,
        notes: notes.trim(),
      });
      setDisplayName("");
      setSpeakingStyle("");
      setNotes("");
      setStatusMsg(`Created character "${res.character.display_name}".`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create character.");
    } finally {
      setCreating(false);
    }
  }

  async function handleMerge(sourceId: string, targetId: string, sourceName: string, targetName: string) {
    const key = `${sourceId}->${targetId}`;
    setMergingKey(key);
    setError(null);
    setStatusMsg(null);
    try {
      await api.mergeCharacters({
        source_character_id: sourceId,
        target_character_id: targetId,
      });
      setStatusMsg(`Merged "${sourceName}" into "${targetName}".`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to merge characters.");
    } finally {
      setMergingKey(null);
    }
  }

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return characters;
    return characters.filter(
      (c) =>
        c.display_name.toLowerCase().includes(q) ||
        (c.speaking_style || "").toLowerCase().includes(q) ||
        (c.notes || "").toLowerCase().includes(q),
    );
  }, [characters, query]);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Users className="h-4 w-4 text-[var(--accent-ink)]" aria-hidden="true" />
          <h1 className="text-base font-semibold tracking-tight">
            Characters{" "}
            <span className="mono font-normal text-[var(--ink-muted)]">({characters.length})</span>
          </h1>
        </div>
        <button
          type="button"
          onClick={load}
          className="apple-pill inline-flex min-h-[36px] items-center gap-1.5 px-3.5 text-xs"
        >
          <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Refresh</span>
        </button>
      </div>

      {/* Create Character Form */}
      <form
        onSubmit={handleCreate}
        className="apple-card grid grid-cols-1 gap-3 p-4 sm:grid-cols-2 lg:grid-cols-12 lg:items-end"
      >
        <div className="lg:col-span-3">
          <label htmlFor="char-new-name" className="mb-1 block text-xs font-medium text-[var(--ink-muted)]">
            Character Name
          </label>
          <input
            id="char-new-name"
            required
            placeholder="e.g. Shen Qingxiao"
            value={displayName}
            onChange={(e) => setDisplayName(e.target.value)}
            className="apple-input min-h-[42px] w-full px-3 text-sm"
          />
        </div>

        <div className="lg:col-span-3">
          <label htmlFor="char-new-style" className="mb-1 block text-xs font-medium text-[var(--ink-muted)]">
            Speaking Style
          </label>
          <input
            id="char-new-style"
            placeholder="e.g. Calm, sharp, cold"
            value={speakingStyle}
            onChange={(e) => setSpeakingStyle(e.target.value)}
            className="apple-input min-h-[42px] w-full px-3 text-sm"
          />
        </div>

        <div className="lg:col-span-2">
          <label htmlFor="char-new-lang" className="mb-1 block text-xs font-medium text-[var(--ink-muted)]">
            Language
          </label>
          <select
            id="char-new-lang"
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
            className="apple-input min-h-[42px] w-full px-3 text-sm"
          >
            <option value="zh">zh (Source)</option>
            <option value="id">id (Indonesian)</option>
            <option value="en">en (English)</option>
          </select>
        </div>

        <div className="lg:col-span-2">
          <label htmlFor="char-new-notes" className="mb-1 block text-xs font-medium text-[var(--ink-muted)]">
            Notes
          </label>
          <input
            id="char-new-notes"
            placeholder="Optional"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            className="apple-input min-h-[42px] w-full px-3 text-sm"
          />
        </div>

        <div className="lg:col-span-2">
          <button
            type="submit"
            disabled={creating || !displayName.trim()}
            className="apple-cta flex min-h-[42px] w-full items-center justify-center gap-1.5 px-4 text-sm disabled:opacity-45"
          >
            {creating ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            ) : (
              <Plus className="h-4 w-4" aria-hidden="true" />
            )}
            <span>Add Character</span>
          </button>
        </div>
      </form>

      {/* Duplicate Character Warnings */}
      {duplicates.length > 0 && (
        <section
          aria-label="Possible duplicate characters"
          className="rounded-[18px] bg-[var(--accent-soft)] p-4 ring-1 ring-inset ring-[var(--accent)]/35 space-y-3"
        >
          <div className="flex items-center gap-2 text-xs font-semibold text-[var(--accent-ink)]">
            <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>
              Possible Duplicate Voice Profiles Detected ({duplicates.length})
            </span>
          </div>
          <div className="space-y-2">
            {duplicates.map((dup) => {
              const keyAB = `${dup.character_a_id}->${dup.character_b_id}`;
              const keyBA = `${dup.character_b_id}->${dup.character_a_id}`;
              const busy = mergingKey === keyAB || mergingKey === keyBA;
              return (
                <div
                  key={`${dup.character_a_id}-${dup.character_b_id}-${dup.embedding_model}`}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-[12px] bg-[var(--surface)] px-3.5 py-2.5 text-xs"
                >
                  <div className="min-w-0">
                    <span className="font-semibold">{dup.character_a_name}</span>
                    <span className="mx-1.5 text-[var(--ink-muted)]">&harr;</span>
                    <span className="font-semibold">{dup.character_b_name}</span>
                    <span className="ml-2 mono text-[11px] text-[var(--accent-ink)]">
                      {Math.round(dup.similarity * 100)}% match ({dup.embedding_model} · {dup.embedding_version})
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        handleMerge(
                          dup.character_b_id,
                          dup.character_a_id,
                          dup.character_b_name,
                          dup.character_a_name,
                        )
                      }
                      className="apple-pill inline-flex min-h-[32px] items-center gap-1 px-3 text-[11px] disabled:opacity-45"
                    >
                      <GitMerge className="h-3 w-3" aria-hidden="true" />
                      Keep {dup.character_a_name}
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        handleMerge(
                          dup.character_a_id,
                          dup.character_b_id,
                          dup.character_a_name,
                          dup.character_b_name,
                        )
                      }
                      className="apple-pill inline-flex min-h-[32px] items-center gap-1 px-3 text-[11px] disabled:opacity-45"
                    >
                      <GitMerge className="h-3 w-3" aria-hidden="true" />
                      Keep {dup.character_b_name}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {statusMsg && (
        <div
          role="status"
          className="flex items-center gap-2 rounded-[14px] bg-[var(--ok-soft)] px-4 py-2.5 text-xs text-[var(--ok)]"
        >
          <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{statusMsg}</span>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="flex items-center justify-between gap-3 rounded-[14px] bg-[var(--danger-soft)] px-4 py-3 text-xs text-[var(--danger)]"
        >
          <span className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
            {error}
          </span>
          <button type="button" onClick={load} className="apple-pill min-h-[34px] px-3 text-xs">
            Retry
          </button>
        </div>
      )}

      {/* Search */}
      <div className="relative max-w-sm">
        <Search
          className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--ink-muted)]"
          aria-hidden="true"
        />
        <label htmlFor="characters-search" className="sr-only">
          Search characters
        </label>
        <input
          id="characters-search"
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search characters..."
          className="apple-input min-h-[42px] w-full pl-9 pr-3 text-sm"
        />
      </div>

      {/* Character Cards */}
      {loading ? (
        <div className="apple-card flex items-center justify-center gap-2 py-12 text-xs text-[var(--ink-muted)]">
          <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
          <span>Loading character registry...</span>
        </div>
      ) : filtered.length === 0 ? (
        <div className="apple-card py-12 text-center text-sm text-[var(--ink-muted)]">
          {characters.length === 0
            ? "No registered characters yet. Create one above or assign speakers inside the Transcript Editor."
            : "No characters match your search."}
        </div>
      ) : (
        <div className="space-y-4">
          {filtered.map((char) => (
            <CharacterCard
              key={char.id}
              character={char}
              onUpdated={(updated) =>
                setCharacters((prev) => prev.map((c) => (c.id === updated.id ? updated : c)))
              }
              onDeleted={(id) => {
                setCharacters((prev) => prev.filter((c) => c.id !== id));
                setDuplicates((prev) =>
                  prev.filter((d) => d.character_a_id !== id && d.character_b_id !== id),
                );
              }}
              onError={setError}
              onStatus={setStatusMsg}
            />
          ))}
        </div>
      )}
    </div>
  );
}
