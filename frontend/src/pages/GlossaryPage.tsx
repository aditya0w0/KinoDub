import { useEffect, useMemo, useState } from "react";
import { AlertCircle, Loader2, Plus, Search, Trash2 } from "lucide-react";
import { api } from "../api";
import type { GlossaryEntry } from "../types";

const CATEGORIES: Array<{ value: string; label: string }> = [
  { value: "all", label: "All" },
  { value: "character_name", label: "Characters" },
  { value: "relationship", label: "Relationships" },
  { value: "title_honorific", label: "Titles" },
  { value: "place", label: "Places" },
  { value: "term", label: "Terms" },
];

const CATEGORY_LABEL: Record<string, string> = {
  character_name: "Character",
  relationship: "Relationship",
  title_honorific: "Title",
  place: "Place",
  term: "Term",
};

export function GlossaryPage() {
  const [entries, setEntries] = useState<GlossaryEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const [sourceZh, setSourceZh] = useState("");
  const [targetId, setTargetId] = useState("");
  const [category, setCategory] = useState("character_name");
  const [notes, setNotes] = useState("");

  const [query, setQuery] = useState("");
  const [activeCat, setActiveCat] = useState("all");

  const load = async () => {
    setError(null);
    try {
      const res = await api.listGlossary();
      setEntries(res.entries);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load glossary.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  async function handleAdd(e: React.FormEvent) {
    e.preventDefault();
    if (!sourceZh.trim() || !targetId.trim()) return;
    setSubmitting(true);
    setError(null);
    try {
      await api.createGlossary({
        source_zh: sourceZh.trim(),
        target_id: targetId.trim(),
        category,
        notes: notes.trim(),
      });
      setSourceZh("");
      setTargetId("");
      setNotes("");
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add term.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleDelete(id: number) {
    setError(null);
    try {
      await api.deleteGlossary(id);
      setEntries((prev) => prev.filter((e) => e.id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete term.");
    }
  }

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return entries.filter((e) => {
      if (activeCat !== "all" && e.category !== activeCat) return false;
      if (
        q &&
        !e.source_zh.toLowerCase().includes(q) &&
        !e.target_id.toLowerCase().includes(q) &&
        !(e.notes || "").toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [entries, query, activeCat]);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-base font-semibold tracking-tight">
          Glossary <span className="mono font-normal text-[var(--ink-muted)]">({entries.length})</span>
        </h1>
      </div>

      {/* Add Term Form */}
      <form
        onSubmit={handleAdd}
        className="studio-card grid grid-cols-1 gap-3 p-4 sm:grid-cols-2 lg:grid-cols-12 lg:items-end"
      >
        <div className="lg:col-span-3">
          <label htmlFor="glossary-zh" className="block text-xs font-medium text-[var(--ink-muted)] mb-1">
            Chinese
          </label>
          <input
            id="glossary-zh"
            required
            placeholder="e.g. 漂泊者"
            value={sourceZh}
            onChange={(e) => setSourceZh(e.target.value)}
            className="studio-input min-h-[44px] w-full px-3 text-sm"
          />
        </div>

        <div className="lg:col-span-3">
          <label htmlFor="glossary-target" className="block text-xs font-medium text-[var(--ink-muted)] mb-1">
            Translation
          </label>
          <input
            id="glossary-target"
            required
            placeholder="e.g. Rover"
            value={targetId}
            onChange={(e) => setTargetId(e.target.value)}
            className="studio-input min-h-[44px] w-full px-3 text-sm"
          />
        </div>

        <div className="lg:col-span-2">
          <label htmlFor="glossary-cat" className="block text-xs font-medium text-[var(--ink-muted)] mb-1">
            Category
          </label>
          <select
            id="glossary-cat"
            value={category}
            onChange={(e) => setCategory(e.target.value)}
            className="studio-input min-h-[44px] w-full px-3 text-sm"
          >
            <option value="character_name">Character</option>
            <option value="relationship">Relationship</option>
            <option value="title_honorific">Title</option>
            <option value="place">Place</option>
            <option value="term">Term</option>
          </select>
        </div>

        <div className="lg:col-span-2">
          <label htmlFor="glossary-notes" className="block text-xs font-medium text-[var(--ink-muted)] mb-1">
            Notes
          </label>
          <input
            id="glossary-notes"
            placeholder="Optional"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            className="studio-input min-h-[44px] w-full px-3 text-sm"
          />
        </div>

        <div className="lg:col-span-2">
          <button
            type="submit"
            disabled={submitting || !sourceZh.trim() || !targetId.trim()}
            className="btn-primary flex min-h-[44px] w-full items-center justify-center gap-1.5 px-4 text-sm disabled:opacity-45"
          >
            <Plus className="h-4 w-4" aria-hidden="true" />
            Add Term
          </button>
        </div>
      </form>

      {error && (
        <div
          role="alert"
          className="flex items-center justify-between gap-3 rounded-lg border border-[var(--danger)] bg-[var(--danger-soft)] px-4 py-3 text-xs text-[var(--danger)]"
        >
          <span className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
            {error}
          </span>
          <button type="button" onClick={load} className="btn-secondary min-h-[36px] px-3 text-xs">
            Retry
          </button>
        </div>
      )}

      {/* Search & Category Filters */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="relative flex-1 max-w-sm">
          <Search
            className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--ink-muted)]"
            aria-hidden="true"
          />
          <label htmlFor="glossary-search" className="sr-only">
            Search glossary
          </label>
          <input
            id="glossary-search"
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search terms..."
            className="studio-input min-h-[44px] w-full pl-9 pr-3 text-sm"
          />
        </div>

        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter by category">
          {CATEGORIES.map((c) => {
            const active = activeCat === c.value;
            return (
              <button
                key={c.value}
                type="button"
                aria-pressed={active}
                onClick={() => setActiveCat(c.value)}
                className={`min-h-[38px] rounded-md border px-3 text-xs font-medium transition-colors ${
                  active
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent-ink)] font-semibold"
                    : "border-[var(--border)] bg-[var(--surface)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                {c.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Term List: Loading / Empty / Responsive Table + Mobile Cards */}
      {loading ? (
        <div className="studio-card flex items-center justify-center gap-2 py-12 text-xs text-[var(--ink-muted)]">
          <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
          <span>Loading glossary...</span>
        </div>
      ) : filtered.length === 0 ? (
        <div className="studio-card py-12 text-center text-sm text-[var(--ink-muted)]">
          {entries.length === 0
            ? "No glossary terms yet. Add one above."
            : "No terms match your filter."}
        </div>
      ) : (
        <>
          {/* Desktop table (md+) */}
          <div className="hidden md:block studio-card overflow-hidden">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-[var(--border)] bg-[var(--surface-2)] text-xs font-semibold text-[var(--ink-muted)]">
                <tr>
                  <th scope="col" className="px-4 py-3">Chinese</th>
                  <th scope="col" className="px-4 py-3">Translation</th>
                  <th scope="col" className="px-4 py-3">Category</th>
                  <th scope="col" className="px-4 py-3">Notes</th>
                  <th scope="col" className="px-4 py-3 w-16 text-right">
                    <span className="sr-only">Delete</span>
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border)]">
                {filtered.map((entry) => (
                  <tr key={entry.id} className="hover:bg-[var(--surface-2)]/50 transition-colors">
                    <td className="px-4 py-2.5 font-medium">{entry.source_zh}</td>
                    <td className="px-4 py-2.5 font-medium text-[var(--accent-ink)]">{entry.target_id}</td>
                    <td className="px-4 py-2.5 text-xs text-[var(--ink-muted)]">
                      {CATEGORY_LABEL[entry.category] || entry.category}
                    </td>
                    <td className="px-4 py-2.5 text-xs text-[var(--ink-muted)]">{entry.notes || "-"}</td>
                    <td className="px-4 py-2 text-right">
                      <button
                        type="button"
                        aria-label={`Delete ${entry.source_zh}`}
                        onClick={() => handleDelete(entry.id)}
                        className="btn-ghost inline-flex h-9 w-9 items-center justify-center hover:text-[var(--danger)]"
                      >
                        <Trash2 className="h-4 w-4" aria-hidden="true" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Mobile cards (< md) */}
          <div className="grid grid-cols-1 gap-2.5 md:hidden">
            {filtered.map((entry) => (
              <div key={entry.id} className="studio-card flex items-center justify-between gap-3 p-3.5">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-baseline gap-2">
                    <span className="font-semibold text-sm">{entry.source_zh}</span>
                    <span className="text-sm font-medium text-[var(--accent-ink)]">{entry.target_id}</span>
                  </div>
                  <div className="mt-0.5 text-xs text-[var(--ink-muted)]">
                    {CATEGORY_LABEL[entry.category] || entry.category}
                    {entry.notes ? ` / ${entry.notes}` : ""}
                  </div>
                </div>
                <button
                  type="button"
                  aria-label={`Delete ${entry.source_zh}`}
                  onClick={() => handleDelete(entry.id)}
                  className="btn-ghost flex h-11 w-11 shrink-0 items-center justify-center hover:text-[var(--danger)]"
                >
                  <Trash2 className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
