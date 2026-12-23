-- Do the canonical tables hold what the GRAF pipeline's working tables say they should?
-- (P5 PR 48.) Run after `pipeline graf load`. It is one read-only SELECT:
--
--   docker compose exec -T db psql -U art_curator -d art_curator \
--     < src/art_curator/pipelines/graf/reconcile.sql
--
-- One row per check, and every `ok` must be `t`:
--   working     what `graf.*` says should be served
--   canonical   what is served (withdrawn items are not)
--   missing     in `graf.*` only        unexpected  in the canonical tables only
--   different   in both, but the facts disagree        examples  a few of those keys
--
-- It does not call `batch.py`: it states the rules again, so a mistake there shows here. A twin is
-- looked for among the canonical `venue-sites` rows, which is what search lists beside GRAF's. So a
-- show dropped from both sides is `missing`, and one listed twice is `unexpected`.
--
-- Not compared: a GRAF event's `kind` and `category`, which `api.CATEGORIES` maps in Python
-- (`test_batch.py`), and `currency`, which the loader fills in. No page text is read.
WITH
latest_sync AS (
    SELECT max(last_seen_at) AS seen_at FROM graf.event_snapshots WHERE source = 'graf'
),
-- GRAF occurrences still in its live window, as local days.
live AS (
    SELECT
        s.source_event_id::text AS event_key,
        o.source_occurrence_id::text AS occurrence_key,
        v.source_venue_id::text AS venue_key,
        v.source_profile_id::text AS profile_id,
        s.title, s.title_en, s.is_free, s.price_min, s.price_max, s.source_url,
        coalesce(s.is_online, false) AS is_online,
        CASE
            WHEN s.web_url_en ~ '^https?://\S+$' THEN s.web_url_en
            WHEN s.web_url_es ~ '^https?://\S+$' THEN s.web_url_es
            WHEN s.web_url_ca ~ '^https?://\S+$' THEN s.web_url_ca
        END AS url,
        (o.starts_at AT TIME ZONE 'Europe/Madrid')::date AS starts_on,
        greatest(
            (coalesce(o.ends_at, o.starts_at) AT TIME ZONE 'Europe/Madrid')::date,
            (o.starts_at AT TIME ZONE 'Europe/Madrid')::date
        ) AS ends_on,
        (o.starts_at AT TIME ZONE 'Europe/Madrid')::time AS start_time
    FROM graf.event_occurrences o
    JOIN graf.event_snapshots s ON s.id = o.event_id
    LEFT JOIN graf.venues v ON v.id = s.venue_id
    WHERE s.source = 'graf'
      AND s.last_seen_at = (SELECT seen_at FROM latest_sync)
      AND o.last_seen_at = s.last_seen_at
),
-- What search lists from the venues' own sites, with the days an open date stands for.
listed_shows AS (
    SELECT
        v.external_id AS venue_key,
        v.attributes ->> 'profile_id' AS profile_id,
        i.title,
        coalesce(o.starts_on, '-infinity'::date) AS first_day,
        coalesce(
            o.ends_on, CASE WHEN i.kind = 'exhibition' THEN 'infinity'::date ELSE o.starts_on END
        ) AS last_day
    FROM items i
    JOIN occurrences o ON o.item_id = i.id
    JOIN venues v ON v.id = i.venue_id
    WHERE i.source = 'venue-sites' AND i.withdrawn_at IS NULL
),
-- Every title to compare, with its accents, case and punctuation gone.
title_keys AS (
    SELECT
        title,
        btrim(regexp_replace(
            replace(lower(regexp_replace(normalize(title, NFKD), '[\u0300-\u036f]', '', 'g')),
                    '&', ' and '),
            '[^[:alnum:]]+', ' ', 'g'
        )) AS key
    FROM (
        SELECT title FROM listed_shows
        UNION SELECT title FROM live
        UNION SELECT title_en FROM live
        UNION SELECT split_part(title, '. ', 1) FROM live
        UNION SELECT split_part(title_en, '. ', 1) FROM live
    ) AS titles
    WHERE title IS NOT NULL
),
twins AS (
    SELECT DISTINCT live.occurrence_key
    FROM live
    JOIN listed_shows AS show
        ON (show.venue_key = live.venue_key OR show.profile_id = live.profile_id)
       AND show.first_day <= live.ends_on
       AND show.last_day >= live.starts_on
    JOIN title_keys AS show_key ON show_key.title = show.title
    JOIN title_keys AS graf_key
        ON graf_key.key = show_key.key
       AND graf_key.title IN (
           live.title, live.title_en,
           split_part(live.title, '. ', 1), split_part(live.title_en, '. ', 1)
       )
),
carried AS (
    SELECT * FROM live WHERE occurrence_key NOT IN (SELECT occurrence_key FROM twins)
),
extracted AS (
    SELECT
        'exhibition-' || e.id AS item_key, e.venue_id, 'exhibition' AS kind, e.title, e.artists,
        e.media, e.themes, e.summary_en, e.at_venue, e.detail_url, e.source_url, NULL AS parent_key,
        e.start_date, e.end_date, NULL::time AS start_time
    FROM graf.exhibitions e
    UNION ALL
    SELECT
        'event-' || a.id, a.venue_id, a.kind, a.title, a.artists,
        a.media, a.themes, a.summary_en, a.at_venue, a.detail_url, a.source_url,
        'exhibition-' || a.exhibition_id,
        a.start_date, a.end_date, a.start_time
    FROM graf.art_events a
),
working (check_name, key, facts) AS (
    SELECT 'places', p.kind || ':' || p.code,
           jsonb_build_array(p.name, p.aliases, p.kind, p.within, p.geom::text)
    FROM graf.places p
    UNION ALL
    SELECT 'venues', v.source_venue_id::text,
           jsonb_build_array(v.name, v.address, v.city, v.province, v.postcode, v.website_url,
                             v.geom::text, v.source_profile_id::text, v.instagram_url)
    FROM graf.venues v WHERE v.source = 'graf'
    UNION ALL
    SELECT DISTINCT 'graf events', event_key,
           jsonb_build_array(title, title_en, venue_key, is_free, price_min, price_max, url,
                             source_url, NOT is_online, is_online, NULL)
    FROM carried
    UNION ALL
    SELECT 'graf occurrences', event_key || '/' || occurrence_key,
           jsonb_build_array(starts_on, ends_on, start_time)
    FROM carried
    UNION ALL
    SELECT 'venue-site shows', x.item_key,
           jsonb_build_array(x.title, x.kind, v.source_venue_id::text, x.artists, x.media,
                             x.themes, x.summary_en, x.detail_url, x.source_url, x.at_venue,
                             x.parent_key)
    FROM extracted x JOIN graf.venues v ON v.id = x.venue_id
    UNION ALL
    SELECT 'venue-site occurrences', x.item_key || '/1',
           jsonb_build_array(x.start_date, x.end_date, x.start_time)
    FROM extracted x WHERE x.start_date IS NOT NULL OR x.end_date IS NOT NULL
),
served AS (
    SELECT i.*, v.external_id AS venue_key, parent.external_id AS parent_key
    FROM items i
    LEFT JOIN venues v ON v.id = i.venue_id
    LEFT JOIN items parent ON parent.id = i.parent_item_id
    WHERE i.withdrawn_at IS NULL
),
canonical (check_name, key, facts) AS (
    SELECT 'places', p.external_id,
           jsonb_build_array(p.name, p.aliases, p.kind, p.within, p.geom::text)
    FROM places p
    UNION ALL
    SELECT 'venues', v.external_id,
           jsonb_build_array(v.name, v.address, v.city, v.region, v.postcode, v.website_url,
                             v.geom::text, v.attributes ->> 'profile_id',
                             v.attributes ->> 'instagram_url')
    FROM venues v
    UNION ALL
    SELECT 'graf events', s.external_id,
           jsonb_build_array(s.title, s.title_en, s.venue_key, s.is_free, s.price_min,
                             s.price_max, s.url, s.source_url, s.at_venue, s.is_online,
                             s.description)
    FROM served s WHERE s.source = 'graf'
    UNION ALL
    SELECT 'graf occurrences', s.external_id || '/' || o.external_id,
           jsonb_build_array(o.starts_on, o.ends_on, o.start_time)
    FROM served s JOIN occurrences o ON o.item_id = s.id WHERE s.source = 'graf'
    UNION ALL
    SELECT 'venue-site shows', s.external_id,
           jsonb_build_array(s.title, s.kind, s.venue_key, s.artists, s.media, s.themes,
                             s.description, s.url, s.source_url, s.at_venue, s.parent_key)
    FROM served s WHERE s.source = 'venue-sites'
    UNION ALL
    SELECT 'venue-site occurrences', s.external_id || '/' || o.external_id,
           jsonb_build_array(o.starts_on, o.ends_on, o.start_time)
    FROM served s JOIN occurrences o ON o.item_id = s.id WHERE s.source = 'venue-sites'
    UNION ALL
    -- Catalunya owns none of the text it shows (ADR 0005), withdrawn items included.
    SELECT 'owner descriptions', i.source || ':' || i.external_id, 'null'::jsonb
    FROM items i WHERE i.description_origin = 'owner'
    UNION ALL
    SELECT 'other sources', r.source || ':' || r.external_id, 'null'::jsonb
    FROM (
        SELECT source, external_id FROM items WHERE source NOT IN ('graf', 'venue-sites')
        UNION ALL SELECT source, external_id FROM venues WHERE source <> 'graf'
        UNION ALL SELECT source, external_id FROM places WHERE source <> 'open-data'
    ) AS r
),
compared AS (
    SELECT
        check_name, key,
        w.key IS NOT NULL AS in_working,
        c.key IS NOT NULL AS in_canonical,
        w.facts IS DISTINCT FROM c.facts AS disagrees
    FROM working w FULL JOIN canonical c USING (check_name, key)
),
checks (position, check_name) AS (
    VALUES (1, 'places'), (2, 'venues'), (3, 'graf events'), (4, 'graf occurrences'),
           (5, 'venue-site shows'), (6, 'venue-site occurrences'), (7, 'owner descriptions'),
           (8, 'other sources')
),
results AS (
    SELECT
        checks.position,
        checks.check_name,
        count(*) FILTER (WHERE in_working) AS working,
        count(*) FILTER (WHERE in_canonical) AS canonical,
        count(*) FILTER (WHERE in_working AND NOT in_canonical) AS missing,
        count(*) FILTER (WHERE in_canonical AND NOT in_working) AS unexpected,
        count(*) FILTER (WHERE in_working AND in_canonical AND disagrees) AS different,
        array_to_string(
            (array_agg(key ORDER BY key) FILTER (WHERE disagrees OR NOT in_working))[1:5], ', '
        ) AS examples
    FROM checks LEFT JOIN compared USING (check_name)
    GROUP BY checks.position, checks.check_name
    UNION ALL
    -- Listed once: from the venue's site, not from GRAF.
    SELECT
        9, 'twins listed twice',
        count(*),
        count(*) FILTER (WHERE listed.key IS NOT NULL),
        0,
        count(*) FILTER (WHERE listed.key IS NOT NULL),
        0,
        string_agg(listed.key, ', ')
    FROM twins
    LEFT JOIN canonical AS listed
        ON listed.check_name = 'graf occurrences'
       AND split_part(listed.key, '/', 2) = twins.occurrence_key
)
SELECT
    check_name AS "check", working, canonical, missing, unexpected, different,
    missing + unexpected + different = 0 AS ok,
    examples
FROM results
ORDER BY position;
