"""
Shared dashboard tracking step for the Comite de Lectura and Sin Guion (RMP)
pipelines. Runs in GitHub Actions right after the capture step.

Design (v2, delta merge):
  1. Reads hilos.md and the Archivos folder straight from Google Drive.
  2. Uses the CURRENTLY PUBLISHED dashboard JSON (news.json / rmp.json) as its
     memory of which episodes are already processed. Never writes to Drive.
  3. For each NEW episode, Claude Opus reads a COMPACT CONTEXT of the current
     JSON + the episode sources and returns ONLY A SMALL DELTA (new/updated
     entries per thread, state, synthesis). Python applies the delta
     deterministically and keeps the meta bookkeeping. Small outputs = cheap +
     no giant-JSON parse failures.
     COMPACT CONTEXT (28-Nov-2026): until then the prompt carried the whole
     published JSON, which had grown to 1.6 MB (news.json) and 1.85 MB
     (rmp.json), about 12 KB more per episode, so cost rose with every episode
     and the prompt was on course to outgrow the model's context window. Now
     each cumulative thread is sent in three tiers by the age of an entry's
     latest date: recent entries in full (CONTEXT_FULL_DAYS), then title +
     dates + summary (CONTEXT_SUMMARY_DAYS), then title + last date only.
     Because the model cannot see the text of the older tiers, an update that
     targets one of them is APPENDED to the stored entry by merge_delta instead
     of replacing it, so no existing text can be lost.
  4. Publishes the updated JSON after each episode, guarded by quality gates.
     Since 24-Nov-2026 the publish target is the private feeds repo
     (Xnegus/dash-feeds): the dashboard server PULLS that repo every 5 minutes
     and validates each file before it goes live (api/pull.php). upload.php is
     the fallback when FEEDS_REPO_TOKEN is not set or the repo push fails.

Config (env):
  SOURCE_NAME           e.g. "Comite de Lectura - Las noticias con Augusto Townsend"
  MOOD_SUBJECT          whose mood the semaforo thread tracks
  DAILY_NEWS_FOLDER_ID  Drive folder that holds hilos.md
  ARCHIVOS_FOLDER_ID    Drive folder with YYYY-MM-DD_*_reporte.md / _transcripcion.md
  OUTPUT_PATH           "news.json" or "rmp.json"
  DASH_JSON_URL         public URL of the currently published JSON
  MIN_EPISODE_DATE      optional floor (YYYY-MM-DD); older episodes are skipped
  ANTHROPIC_MODEL       optional, defaults to claude-opus-4-8
  CONTEXT_FULL_DAYS     optional, default 14: entries this recent go in full
  CONTEXT_SUMMARY_DAYS  optional, default 30: entries this recent (but older
                        than CONTEXT_FULL_DAYS) go as title + dates + summary
  MAX_PROMPT_CHARS      optional, default 900000: above this the two windows
                        are halved until the prompt fits (logged as WARNING)

Secrets (env):
  ANTHROPIC_API_KEY
  GDRIVE_CLIENT_ID / GDRIVE_CLIENT_SECRET / GDRIVE_REFRESH_TOKEN
  DASH_UPLOAD_URL / DASH_UPLOAD_TOKEN   (fallback path)
  FEEDS_REPO_TOKEN      fine-grained token, Contents read/write on the feeds repo
  FEEDS_REPO / FEEDS_BRANCH   optional, default Xnegus/dash-feeds / main
"""

import os
import re
import sys
import json
import time
import base64
import datetime

import requests

BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/125.0 Safari/537.36")
DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
MAX_ATTEMPTS = 2   # Opus calls per episode before giving up
# Bluehost's bot challenge answers cookie-less requests with HTTP 409 + a script
# that sets this cookie. Only matters on the fallback (direct site) path.
SITE_COOKIES = {"humans_21909": "1"}
GITHUB_API = "https://api.github.com"


def cfg(name, default=None, required=False):
    v = os.environ.get(name, default)
    if required and not v:
        sys.exit(f"Missing required env var: {name}")
    return v


def lima_today():
    tz = datetime.timezone(datetime.timedelta(hours=-5))  # America/Lima, no DST
    return datetime.datetime.now(tz).strftime("%Y-%m-%d")


def iso_week(date_str):
    y, m, d = (int(x) for x in date_str.split("-"))
    return datetime.date(y, m, d).isocalendar()[:2]


# --- Google Drive (read only, as the user via OAuth refresh token) -----------
def drive_service():
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    creds = Credentials(
        token=None,
        refresh_token=os.environ["GDRIVE_REFRESH_TOKEN"],
        client_id=os.environ["GDRIVE_CLIENT_ID"],
        client_secret=os.environ["GDRIVE_CLIENT_SECRET"],
        token_uri="https://oauth2.googleapis.com/token",
        scopes=["https://www.googleapis.com/auth/drive"],
    )
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def drive_list_children(svc, folder_id):
    files, page = [], None
    while True:
        resp = svc.files().list(
            q=f"'{folder_id}' in parents and trashed = false",
            fields="nextPageToken, files(id, name, mimeType, modifiedTime)",
            pageSize=1000, pageToken=page,
        ).execute()
        files.extend(resp.get("files", []))
        page = resp.get("nextPageToken")
        if not page:
            break
    return files


def drive_download_text(svc, file_id):
    data = svc.files().get_media(fileId=file_id).execute()
    if isinstance(data, bytes):
        return data.decode("utf-8", "replace")
    return str(data)


def read_hilos(svc, folder_id):
    for f in drive_list_children(svc, folder_id):
        if f["name"].strip().lower() == "hilos.md":
            return drive_download_text(svc, f["id"])
    sys.exit(f"hilos.md not found in Drive folder {folder_id}")


def collect_episodes(svc, folder_id):
    """Return {date: {"reporte": id, "transcripcion": id}} for the Archivos folder."""
    eps = {}
    for f in drive_list_children(svc, folder_id):
        name = f["name"]
        m = DATE_RE.match(name)
        if not m:
            continue
        date = m.group(1)
        kind = ("reporte" if "_reporte" in name
                else "transcripcion" if "_transcripcion" in name else None)
        if not kind:
            continue
        eps.setdefault(date, {})[kind] = f["id"]
    return eps


# --- Dashboard I/O -----------------------------------------------------------
def feeds_repo():
    """(repo, branch, token) when the pull-publish path is configured, else None."""
    token = cfg("FEEDS_REPO_TOKEN")
    if not token:
        return None
    return cfg("FEEDS_REPO", "Xnegus/dash-feeds"), cfg("FEEDS_BRANCH", "main"), token


def _gh(method, url, token, accept="application/vnd.github+json", **kw):
    return requests.request(
        method, url, timeout=120,
        headers={"Authorization": f"Bearer {token}", "Accept": accept,
                 "User-Agent": "dash-tracker/2", "X-GitHub-Api-Version": "2022-11-28"},
        **kw)


def fetch_repo_json(path):
    """Current copy of `path` in the feeds repo; None if the file is not there yet."""
    repo, branch, token = feeds_repo()
    r = _gh("GET", f"{GITHUB_API}/repos/{repo}/contents/{path}", token,
            accept="application/vnd.github.raw+json", params={"ref": branch})
    if r.status_code == 404:
        return None
    if r.status_code != 200:
        sys.exit(f"Feeds repo read failed for {path}: HTTP {r.status_code} {r.text[:200]}")
    return r.json()


def fetch_site_json(url):
    """Currently published copy on the site; None only on a genuine 404.

    Any other failure aborts: starting from an empty document would reprocess
    every episode and overwrite the live feed with a near-empty file.
    """
    try:
        r = requests.get(url + "?_=" + str(int(time.time())),
                         headers={"User-Agent": BROWSER_UA}, cookies=SITE_COOKIES,
                         timeout=60)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    except Exception as e:
        sys.exit(f"Could not fetch current {url}: {e}. Aborting (not starting empty).")


def fetch_published_json(url, path):
    """Memory of processed episodes: the fuller of the repo copy and the site copy.

    The site copy can be ahead of the repo right after the switch (a run that
    still published through upload.php); the repo copy can be ahead of the site
    for up to 5 minutes (pull interval).
    """
    site = fetch_site_json(url)
    if not feeds_repo():
        return site
    repo_doc = fetch_repo_json(path)
    if repo_doc is None:
        return site
    if site is not None and len(processed_dates(site)) > len(processed_dates(repo_doc)):
        print("Site copy is ahead of the feeds repo; using the site copy as base.")
        return site
    return repo_doc


def publish_repo(body, path, note):
    repo, branch, token = feeds_repo()
    url = f"{GITHUB_API}/repos/{repo}/contents/{path}"
    last = None
    for attempt in range(3):
        sha = None
        r = _gh("GET", url, token, params={"ref": branch})
        if r.status_code == 200:
            sha = r.json().get("sha")
        elif r.status_code != 404:
            last = f"sha lookup HTTP {r.status_code} {r.text[:200]}"
            time.sleep(5)
            continue
        payload = {"message": f"{path}: {note}", "branch": branch,
                   "content": base64.b64encode(body).decode("ascii")}
        if sha:
            payload["sha"] = sha
        r = _gh("PUT", url, token, json=payload)
        print("feeds repo ->", r.status_code)
        if r.status_code in (200, 201):
            return
        last = f"PUT HTTP {r.status_code} {r.text[:200]}"
        time.sleep(5)       # 409 = sha moved under us; loop re-reads it
    raise RuntimeError(f"feeds repo publish failed: {last}")


def publish_upload(body, path):
    url = cfg("DASH_UPLOAD_URL", required=True)
    token = cfg("DASH_UPLOAD_TOKEN", required=True)
    r = requests.post(
        url,
        data={"token": token, "path": path},
        files={"file": (path, body, "application/json")},
        headers={"User-Agent": BROWSER_UA}, cookies=SITE_COOKIES,
        timeout=120,
    )
    print("upload.php ->", r.status_code, r.text[:300])
    if r.status_code == 409 and "humans_" in r.text:
        sys.exit("upload.php answered the host bot challenge (HTTP 409) even with "
                 "the cookie; the cookie name may have changed.")
    r.raise_for_status()


def publish(json_obj, path, note="update"):
    body = json.dumps(json_obj, ensure_ascii=False, indent=2).encode("utf-8")
    if feeds_repo():
        try:
            publish_repo(body, path, note)
            return
        except Exception as e:
            print(f"WARNING: {e}. Falling back to upload.php.")
    publish_upload(body, path)


# --- Claude Opus: delta extraction -------------------------------------------
def anthropic_client():
    from anthropic import Anthropic
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def processed_dates(doc):
    if not doc:
        return set()
    return set((doc.get("meta") or {}).get("processed_episodes") or [])


EMPTY_DOC = {"meta": {"processed_episodes": []}, "threads": []}


THREAD_FIELDS = ("slug", "title", "mode", "synthesis", "watchlist", "state",
                 "state_rationale", "state_score", "episode")


def _days_between(later, earlier):
    try:
        y1, m1, d1 = (int(x) for x in later.split("-"))
        y0, m0, d0 = (int(x) for x in earlier.split("-"))
        return (datetime.date(y1, m1, d1) - datetime.date(y0, m0, d0)).days
    except Exception:
        return 10 ** 6   # undated or malformed: treat as very old


def build_context(current_doc, ep_date, full_days, summary_days):
    """Compact view of the published document for the prompt.

    Returns (context_doc, full_titles). full_titles maps thread slug -> set of
    entry titles that the model sees IN FULL; merge_delta may replace only
    those, everything else is appended to.
    Tiers, by the age of an entry's latest date against the reference date
    (the later of the episode date and the last processed episode):
      entries      full entry: age <= full_days, group "semana-en-curso", or a
                   "replace" thread (those are small and rewritten every time)
      older        title + dates + summary: age <= summary_days
      older_index  title + last date + number of dates: everything else
    """
    pd = processed_dates(current_doc)
    ref = max([ep_date] + ([max(pd)] if pd else []))
    ctx = {"threads": []}
    full_titles = {}
    for t in current_doc.get("threads") or []:
        ct = {k: t[k] for k in THREAD_FIELDS if t.get(k) is not None}
        full, older, index = [], [], []
        titles = set()
        for e in t.get("entries") or []:
            if not isinstance(e, dict):
                continue
            last_date = entry_max_date(e)
            age = _days_between(ref, last_date) if last_date else 10 ** 6
            if (t.get("mode") == "replace" or age <= full_days
                    or e.get("group") == "semana-en-curso"):
                full.append(e)
                titles.add((e.get("title") or "").strip())
            elif age <= summary_days:
                older.append({"title": e.get("title"), "dates": e.get("dates"),
                              "summary": e.get("summary")})
            else:
                index.append({"title": e.get("title"), "last": last_date,
                              "n": len(e.get("dates") or [])})
        ct["entries"] = full
        if older:
            ct["older"] = older
        if index:
            ct["older_index"] = index
        ctx["threads"].append(ct)
        full_titles[t.get("slug")] = titles
    return ctx, full_titles


def build_prompt(current_doc, hilos, source_name, mood_subject, ep_date,
                 reporte, transcripcion, full_days=14, summary_days=30):
    """Returns (prompt, full_titles); see build_context."""
    context_doc, full_titles = build_context(current_doc, ep_date, full_days, summary_days)
    current_json = json.dumps(context_doc, ensure_ascii=False, separators=(",", ":"))
    last = max(processed_dates(current_doc)) if processed_dates(current_doc) else None
    week_note = ""
    if last and iso_week(ep_date) != iso_week(last):
        week_note = (f"- ATENCION: {ep_date} abre una semana ISO nueva (ultimo episodio: {last}). "
                     "El sistema YA movio a group \"historial\" las entradas de semanas anteriores; "
                     "NO emitas updated_entries solo para cambiar el group. Las entradas nuevas de este "
                     "episodio en el hilo de temas de la semana llevan group \"semana-en-curso\".\n")
    prompt = f"""Eres el motor de seguimiento de hilos del podcast "{source_name}" para un dashboard web personal. Lee el JSON actual y el episodio nuevo, y devuelve UNICAMENTE UN DELTA en JSON con los cambios que este episodio provoca. NO devuelvas el documento completo.

## Hilos vigentes (hilos.md). El seguimiento debe corresponder a estos; un hilo de hilos.md que no exista en el JSON actual se crea via el delta (incluye title y mode).
{hilos}

## JSON actual de seguimiento (contexto COMPACTO; NO lo re-emitas)
Cada hilo trae sus entradas en tres niveles segun su antiguedad:
- "entries": entradas recientes (ultimos {full_days} dias, o de la semana en curso), COMPLETAS.
- "older": entradas mas antiguas (hasta {summary_days} dias), solo title + dates + summary. Su text existe en el sistema pero NO se muestra.
- "older_index": el resto del historial, solo title + last (ultima fecha) + n (numero de fechas). Su text y summary existen en el sistema pero NO se muestran.
Los tres niveles son entradas EXISTENTES: no dupliques ninguna en new_entries.
{current_json}

## Episodio nuevo a integrar: {ep_date}

### Reporte por temas
{reporte}

### Transcripcion completa
{transcripcion}

## Formato del delta (tu UNICA salida)
{{
  "threads": [
    {{
      "slug": "slug-existente-o-nuevo",
      "title": "solo obligatorio si el hilo es NUEVO",
      "mode": "cumulative | replace (solo si el hilo es NUEVO)",
      "synthesis": "opcional: nueva sintesis del hilo si cambia",
      "watchlist": "opcional",
      "state": "opcional (solo hilo del animo): green | amber | red",
      "state_rationale": "opcional: 1-2 frases",
      "state_score": "opcional (solo hilo del animo): entero 0-100",
      "episode": {{"date": "{ep_date}", "title": "..."}},
      "replace_entries": [entrada, ...],
      "new_entries": [entrada, ...],
      "updated_entries": [{{"match_title": "titulo EXACTO de la entrada existente", "entry": entrada_completa_reescrita}}]
    }}
  ]
}}
entrada = {{"title": str, "dates": ["YYYY-MM-DD", ...], "text": str, "summary": str, "quote"?: str, "group"?: str, "tags"?: [str], "links"?: [...]}}

## Reglas
- Usa EXACTAMENTE los slugs existentes del JSON actual. No inventes slugs nuevos para hilos que ya existen.
- Hilos "replace" (p. ej. temas de la ultima edicion): usa replace_entries con la lista completa nueva (episodio {ep_date}), e incluye "episode".
- Hilos "cumulative": si un tema (saga) YA tiene entrada, usa updated_entries (match_title = titulo exacto actual); NO la dupliques en new_entries. Temas realmente nuevos van en new_entries con dates=["{ep_date}"]. Como escribir la entrada de updated_entries depende del nivel donde esta la entrada existente:
  a) Si esta en "entries" (la ves completa): reescribela completa; AGREGA "{ep_date}" a dates y actualiza text/summary. Tu version REEMPLAZA a la anterior.
  b) Si esta en "older" o en "older_index" (NO ves su text): NO intentes reconstruir el texto anterior. Escribe en "text" SOLO lo nuevo que aporta este episodio (el sistema lo AGREGA al final del text existente y une las fechas), pon dates=["{ep_date}"], y en "summary" el resumen actualizado de la saga (parte del summary que ves en "older"; si solo ves el titulo, resume el estado actual segun este episodio). Usa como "title" el mismo titulo existente.
- CADA entrada (nueva o reescrita) lleva "summary": resumen ejecutivo denso en hechos (actores, fechas, cifras), menos de 100 palabras, en espanol.
- Hilo del animo sobre la viabilidad del Peru ({mood_subject}): emite state y state_rationale reflejando el animo VIGENTE (no el promedio historico), basado en los comentarios editoriales de la transcripcion; incluye una cita breve en quote de la entrada si aplica. Cambia el estado solo si el tono lo justifica.
- En el hilo del animo emite SIEMPRE ademas "state_score": un ENTERO 0-100 (0 = pesimismo maximo / rojo, 100 = optimismo maximo / verde), coherente con state (aprox red 0-35, amber 36-65, green 66-100) pero con variacion fina episodio a episodio segun el tono editorial del dia; emitelo aunque state no cambie. NOTA PARA FUTURAS EDICIONES DE ESTE PROMPT: conservar state_score, alimenta el historial de scoring del dashboard (lights_history.json).
- Etiqueta "hapag-lloyd" en tags cuando el tema toque puertos, comercio exterior, commodities, tipo de cambio, fletes o politica economica peruana.
{week_note}- Omite del delta todo hilo sin cambios. NO toques meta (el sistema la actualiza).
- Ortografia espanola completa (tildes y enes). NO uses em-dash ni el simbolo de tilde solo. Montos en dolares formato USD 250,500.50. No inventes nada que no este en las fuentes.

## Salida
UNICAMENTE el JSON del delta. Sin texto antes o despues, sin ```."""
    return prompt, full_titles


def extract_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n", "", text)
        text = re.sub(r"\n```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in model response.")
    return json.loads(text[start:end + 1])


def validate_delta(delta, ep_date):
    if not isinstance(delta, dict) or not isinstance(delta.get("threads"), list):
        raise ValueError("Delta has no threads list.")
    if not delta["threads"]:
        raise ValueError("Delta is empty (no thread changes for the episode).")
    for th in delta["threads"]:
        if not th.get("slug"):
            raise ValueError("Delta thread without slug.")
        for ent in (th.get("replace_entries") or []) + (th.get("new_entries") or []) + \
                   [u.get("entry") for u in th.get("updated_entries") or []]:
            if not isinstance(ent, dict) or not ent.get("title"):
                raise ValueError(f"Invalid entry in thread {th['slug']}.")
            if not ent.get("summary"):
                raise ValueError(f"Entry '{ent.get('title')}' in {th['slug']} lacks summary.")
            if not ent.get("dates"):
                raise ValueError(f"Entry '{ent.get('title')}' in {th['slug']} lacks dates.")


def opus_delta(client, model, current_doc, hilos, source_name, mood_subject,
               ep_date, reporte, transcripcion):
    full_days = int(cfg("CONTEXT_FULL_DAYS", "14"))
    summary_days = max(int(cfg("CONTEXT_SUMMARY_DAYS", "30")), full_days)
    max_chars = int(cfg("MAX_PROMPT_CHARS", "900000"))
    prompt, full_titles = build_prompt(current_doc, hilos, source_name, mood_subject,
                                       ep_date, reporte, transcripcion,
                                       full_days, summary_days)
    # Size guard: never let the prompt creep back toward the context limit.
    while len(prompt) > max_chars and (full_days > 2 or summary_days > 2):
        full_days = max(2, full_days // 2)
        summary_days = max(full_days, summary_days // 2)
        print(f"  WARNING: prompt is {len(prompt)} chars (limit {max_chars}); "
              f"retrying with CONTEXT_FULL_DAYS={full_days}, CONTEXT_SUMMARY_DAYS={summary_days}.")
        prompt, full_titles = build_prompt(current_doc, hilos, source_name, mood_subject,
                                           ep_date, reporte, transcripcion,
                                           full_days, summary_days)
    n_full = sum(len(v) for v in full_titles.values())
    print(f"  Prompt for {ep_date}: {len(prompt)} chars; {n_full} entries in full "
          f"(windows {full_days}/{summary_days} days); full document is "
          f"{len(json.dumps(current_doc, ensure_ascii=False))} chars.")
    last_err = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with client.messages.stream(
                model=model,
                max_tokens=32000,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                final = stream.get_final_message()
            usage = getattr(final, "usage", None)
            if usage is not None:
                print(f"  Opus usage for {ep_date} (attempt {attempt}): "
                      f"input {getattr(usage, 'input_tokens', '?')} tokens, "
                      f"output {getattr(usage, 'output_tokens', '?')} tokens.")
            text = "".join(b.text for b in final.content if getattr(b, "type", "") == "text")
            delta = extract_json(text)
            validate_delta(delta, ep_date)
            return delta, full_titles
        except (ValueError, json.JSONDecodeError) as e:
            last_err = e
            print(f"  Attempt {attempt}/{MAX_ATTEMPTS} for {ep_date} returned a bad delta: {e}")
    raise RuntimeError(f"Could not get a valid delta for {ep_date}: {last_err}")


# --- Deterministic merge ------------------------------------------------------
def entry_max_date(e):
    return max(e.get("dates") or [""])


def rotate_weeks(doc, ep_date):
    """Weekly rotation, done here and not left to the model (30-Nov-2026).

    Any entry with group "semana-en-curso" whose latest date is in an earlier
    ISO week than the reference date (the later of the episode date and the
    last processed episode) becomes "historial". Until 30-Nov-2026 the prompt
    asked the model to emit one updated_entries item per entry; it moved the
    week that had just ended and skipped older leftovers, which then stayed in
    "semana-en-curso" for good (27 in news.json, 67 in rmp.json) and were sent
    in full to the model on every episode. Returns the number moved.
    """
    pd = processed_dates(doc)
    ref_week = iso_week(max([ep_date] + ([max(pd)] if pd else [])))
    moved = 0
    for t in doc.get("threads") or []:
        for e in t.get("entries") or []:
            if not isinstance(e, dict) or e.get("group") != "semana-en-curso":
                continue
            last_date = entry_max_date(e)
            try:
                stale = iso_week(last_date) != ref_week
            except Exception:
                stale = True
            if stale:
                e["group"] = "historial"
                moved += 1
    return moved


def append_merge(target, entry, ep_date):
    """Fold an update into a stored entry WITHOUT discarding anything.

    Used when the model could not see the stored entry in full (tiers "older"
    and "older_index" of build_context): its "text" is only what the episode
    adds, so it is appended; dates, tags and links are unioned; the summary is
    replaced; the stored title is kept so later matches still work.
    """
    dates = [d for d in (target.get("dates") or []) if isinstance(d, str)]
    for d in list(entry.get("dates") or []) + [ep_date]:
        if isinstance(d, str) and d not in dates:
            dates.append(d)
    target["dates"] = sorted(dates)
    old_text = (target.get("text") or "").rstrip()
    new_text = (entry.get("text") or "").strip()
    if new_text and new_text not in old_text:
        target["text"] = (old_text + "\n\n" + new_text) if old_text else new_text
    if entry.get("summary"):
        target["summary"] = entry["summary"]
    for field in ("quote", "group"):
        if entry.get(field):
            target[field] = entry[field]
    for field in ("tags", "links"):
        new_items = entry.get(field)
        if isinstance(new_items, list) and new_items:
            merged = list(target.get(field) or []) if isinstance(target.get(field), list) else []
            for item in new_items:
                if item not in merged:
                    merged.append(item)
            target[field] = merged


def merge_delta(current, delta, ep_date, today, source_name, full_titles=None):
    """full_titles: slug -> titles the model saw in full (from build_context).
    None keeps the pre-28-Nov-2026 behaviour (every update replaces)."""
    doc = current
    meta = doc.setdefault("meta", {})
    meta.setdefault("title", "Seguimiento de hilos")
    meta.setdefault("source", source_name)
    threads = doc.setdefault("threads", [])

    for th in delta["threads"]:
        slug = th["slug"]
        t = next((x for x in threads if x.get("slug") == slug), None)
        if t is None:
            if not th.get("title"):
                print(f"  WARNING: delta references unknown thread '{slug}' without title; skipping it.")
                continue
            t = {"id": max([x.get("id") or 0 for x in threads], default=0) + 1,
                 "slug": slug, "title": th["title"],
                 "mode": th.get("mode") or "cumulative", "entries": []}
            threads.append(t)
        for field in ("synthesis", "watchlist", "state", "state_rationale", "state_score", "episode"):
            if th.get(field) is not None:
                t[field] = th[field]
        entries = t.setdefault("entries", [])
        seen_full = None if full_titles is None else full_titles.get(slug, set())

        def replaceable(e):
            return seen_full is None or (e.get("title") or "").strip() in seen_full

        if th.get("replace_entries") is not None:
            entries[:] = th["replace_entries"]
        else:
            for u in th.get("updated_entries") or []:
                target = next((e for e in entries if (e.get("title") or "").strip() ==
                               (u.get("match_title") or "").strip()), None)
                if target is None:
                    print(f"  WARNING: no entry titled '{u.get('match_title')}' in {slug}; adding as new.")
                    entries.append(u["entry"])
                elif replaceable(target):
                    target.clear()
                    target.update(u["entry"])
                else:
                    append_merge(target, u["entry"], ep_date)
            for ne in th.get("new_entries") or []:
                dup = next((e for e in entries if (e.get("title") or "").strip() ==
                            (ne.get("title") or "").strip()), None)
                if dup is not None and replaceable(dup):
                    dup.clear()
                    dup.update(ne)
                elif dup is not None:
                    append_merge(dup, ne, ep_date)
                else:
                    entries.append(ne)
        entries.sort(key=entry_max_date, reverse=True)

    pe = sorted(set((meta.get("processed_episodes") or [])) | {ep_date})
    meta["processed_episodes"] = pe
    meta["last_update"] = today
    meta["last_episode"] = pe[-1]
    meta["episodes_covered"] = len(pe)
    meta["date_range"] = f"{pe[0]} a {pe[-1]}"
    rotate_weeks(doc, ep_date)
    return doc


# --- Orchestration -----------------------------------------------------------
def main():
    source_name = cfg("SOURCE_NAME", required=True)
    mood_subject = cfg("MOOD_SUBJECT", required=True)
    daily_folder = cfg("DAILY_NEWS_FOLDER_ID", required=True)
    archivos_folder = cfg("ARCHIVOS_FOLDER_ID", required=True)
    output_path = cfg("OUTPUT_PATH", required=True)
    dash_json_url = cfg("DASH_JSON_URL", required=True)
    model = cfg("ANTHROPIC_MODEL", "claude-opus-4-8")
    today = lima_today()

    svc = drive_service()
    episodes = collect_episodes(svc, archivos_folder)
    if not episodes:
        print("No episode files in Archivos; nothing to do.")
        return

    current = fetch_published_json(dash_json_url, output_path) or dict(EMPTY_DOC)
    already = processed_dates(current)
    new_dates = sorted(d for d in episodes if d not in already)

    min_date = cfg("MIN_EPISODE_DATE")
    if min_date:
        skipped = [d for d in new_dates if d < min_date]
        if skipped:
            print(f"Skipping {len(skipped)} episode(s) older than MIN_EPISODE_DATE={min_date}: {skipped}")
        new_dates = [d for d in new_dates if d >= min_date]

    if not new_dates:
        print(f"No new episodes. {len(already)} already processed. Nothing to publish.")
        return

    print(f"New episodes to process (chronological): {new_dates}")
    hilos = read_hilos(svc, daily_folder)
    client = anthropic_client()

    published_any = False
    for d in new_dates:
        parts = episodes[d]
        if "reporte" not in parts or "transcripcion" not in parts:
            print(f"  {d}: missing reporte or transcripcion, skipping this episode.")
            continue
        reporte = drive_download_text(svc, parts["reporte"])
        transcripcion = drive_download_text(svc, parts["transcripcion"])
        prev_count = len(processed_dates(current))
        print(f"  Processing {d} with {model} (delta mode) ...")
        moved = rotate_weeks(current, d)
        if moved:
            print(f"  Week rotation before {d}: {moved} entries moved to historial.")
        delta, full_titles = opus_delta(client, model, current, hilos, source_name,
                                        mood_subject, d, reporte, transcripcion)
        # merge_delta edits `current` in place, so take the "before" counts first.
        before = {t.get("slug"): len(t.get("entries") or [])
                  for t in current.get("threads") or [] if t.get("mode") != "replace"}
        updated = merge_delta(current, delta, d, today, source_name, full_titles)

        # Quality gates (merge is deterministic, but keep the belt and braces).
        if d not in processed_dates(updated):
            sys.exit(f"{d} not registered after merge; aborting.")
        if len(processed_dates(updated)) != prev_count + 1:
            sys.exit(f"Episode count did not grow by 1 for {d}; aborting.")
        if not updated.get("threads"):
            sys.exit(f"Result for {d} has no threads; aborting.")
        for t in updated["threads"]:
            if t.get("mode") != "replace" and len(t.get("entries") or []) < before.get(t.get("slug"), 0):
                sys.exit(f"Cumulative thread {t.get('slug')} lost entries on {d} "
                         f"({before[t.get('slug')]} -> {len(t.get('entries') or [])}); aborting.")

        publish(updated, output_path, f"through {d}")   # per episode so progress persists
        current = updated
        published_any = True
        changed = [t["slug"] for t in delta["threads"]]
        print(f"  Published {output_path} through {d}: "
              f"{len(processed_dates(current))} episodes, {len(current['threads'])} threads. "
              f"Changed threads: {changed}")

    print("Done." if published_any else "Nothing published.")


if __name__ == "__main__":
    main()
