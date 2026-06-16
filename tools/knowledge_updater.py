"""
Research paper crawler for weather-disaster-agent.
Sources: ArXiv (cs.CV, eess.SP, physics.ao-ph, cs.LG), Semantic Scholar.
Updates SECOND-KNOWLEDGE-BRAIN.md weekly with new papers.
Runs standalone or via APScheduler.
"""
import asyncio
import hashlib
import logging
import re
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

ARXIV_API = "http://export.arxiv.org/api/query"
S2_API = "https://api.semanticscholar.org/graph/v1/paper/search"

KNOWLEDGE_BRAIN_PATH = Path(__file__).parent.parent / "SECOND-KNOWLEDGE-BRAIN.md"

ARXIV_QUERIES = [
    "deep learning weather forecasting",
    "satellite image storm classification neural network",
    "flood prediction LSTM transformer",
    "earthquake early warning machine learning",
    "wildfire detection remote sensing",
]

S2_QUERIES = [
    "numerical weather prediction deep learning 2024",
    "tropical cyclone intensity forecasting CNN",
    "precipitation nowcasting neural network",
    "earthquake magnitude prediction deep learning",
    "forest fire detection satellite deep learning",
]

DOMAIN_KEYWORDS = [
    "weather forecasting",
    "numerical weather prediction",
    "NWP",
    "satellite imagery",
    "flood prediction",
    "flash flood",
    "earthquake detection",
    "wildfire detection",
    "storm surge",
    "tropical cyclone",
    "hurricane",
    "typhoon",
    "LSTM meteorology",
    "transformer time series",
    "climate extremes",
    "disaster risk reduction",
    "precipitation nowcasting",
    "remote sensing",
    "Chronos",
    "Swin Transformer",
]


@dataclass
class PaperEntry:
    title: str
    authors: str
    year: int
    venue: str
    url: str
    abstract: str
    key_finding: str
    relevance_score: float
    recency_score: float


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _score_paper(entry: PaperEntry, current_year: int, recency_w: float = 0.6, relevance_w: float = 0.4) -> float:
    age = max(0, current_year - entry.year)
    recency = max(0.0, 1.0 - age / 10.0)
    text = (entry.title + " " + entry.abstract).lower()
    hits = sum(1 for kw in DOMAIN_KEYWORDS if kw.lower() in text)
    relevance = min(hits / max(len(DOMAIN_KEYWORDS) * 0.3, 1), 1.0)
    return recency_w * recency + relevance_w * relevance


class KnowledgeUpdater:
    def __init__(self, config: dict, memory=None):
        self.config = config
        self.memory = memory
        self.arxiv_categories = config.get("arxiv_categories", ["cs.CV", "eess.SP", "physics.ao-ph"])
        self.max_results = config.get("arxiv_max_results", 30)
        self.top_n = config.get("top_n_papers", 10)
        self.recency_w = config.get("recency_weight", 0.6)
        self.relevance_w = config.get("relevance_weight", 0.4)

    async def run_update(self) -> dict:
        """Crawl ArXiv + Semantic Scholar, deduplicate, score, append top papers."""
        logger.info("Knowledge update started...")
        all_papers = []

        # ArXiv crawl
        for query in ARXIV_QUERIES:
            papers = await asyncio.get_event_loop().run_in_executor(
                None, self._crawl_arxiv, query
            )
            all_papers.extend(papers)

        # Semantic Scholar crawl
        for query in S2_QUERIES:
            papers = await asyncio.get_event_loop().run_in_executor(
                None, self._crawl_s2, query
            )
            all_papers.extend(papers)

        # Deduplicate
        unique = self._deduplicate(all_papers)

        # Score and pick top-N
        year = datetime.now(timezone.utc).year
        scored = sorted(unique, key=lambda p: _score_paper(p, year, self.recency_w, self.relevance_w), reverse=True)
        top_papers = scored[:self.top_n]

        # Append to SECOND-KNOWLEDGE-BRAIN.md
        new_count = self._append_to_brain(top_papers)

        total_known = len(self.memory.get_known_paper_hashes()) if self.memory else 0
        msg = f"{new_count} new papers added. Total indexed: {total_known}."
        logger.info("Knowledge update complete: %s", msg)
        return {"new_papers": new_count, "total_known": total_known, "message": msg}

    def _crawl_arxiv(self, query: str) -> list:
        """Crawl ArXiv Atom/XML feed."""
        categories = "+OR+".join(f"cat:{c}" for c in self.arxiv_categories)
        search = urllib.parse.quote(f"({query}) AND ({categories})")
        url = f"{ARXIV_API}?search_query={search}&start=0&max_results={self.max_results}&sortBy=submittedDate&sortOrder=descending"
        try:
            with urllib.request.urlopen(url, timeout=20) as resp:
                xml_text = resp.read().decode("utf-8")
        except Exception as exc:
            logger.warning("ArXiv crawl failed for '%s': %s", query, exc)
            return []

        papers = []
        try:
            root = ET.fromstring(xml_text)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("atom:entry", ns):
                title = (entry.findtext("atom:title", "", ns) or "").strip().replace("\n", " ")
                abstract = (entry.findtext("atom:summary", "", ns) or "").strip().replace("\n", " ")[:400]
                url_el = entry.find("atom:id", ns)
                paper_url = url_el.text.strip() if url_el is not None else ""
                published = entry.findtext("atom:published", "", ns) or ""
                year = int(published[:4]) if len(published) >= 4 else datetime.now(timezone.utc).year
                authors_els = entry.findall("atom:author/atom:name", ns)
                authors = ", ".join(a.text for a in authors_els[:3] if a.text)
                if len(authors_els) > 3:
                    authors += " et al."

                papers.append(PaperEntry(
                    title=title,
                    authors=authors,
                    year=year,
                    venue="ArXiv",
                    url=paper_url,
                    abstract=abstract,
                    key_finding=abstract[:200],
                    relevance_score=0.0,
                    recency_score=0.0,
                ))
        except ET.ParseError as exc:
            logger.warning("ArXiv XML parse error: %s", exc)
        return papers

    def _crawl_s2(self, query: str) -> list:
        """Crawl Semantic Scholar Graph API."""
        params = urllib.parse.urlencode({
            "query": query,
            "limit": 10,
            "fields": "title,authors,year,venue,externalIds,abstract",
        })
        url = f"{S2_API}?{params}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "weather-disaster-agent/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                import json
                data = json.loads(resp.read())
        except Exception as exc:
            logger.warning("Semantic Scholar crawl failed for '%s': %s", query, exc)
            return []

        papers = []
        for item in data.get("data", []):
            title = item.get("title", "")
            year = item.get("year") or datetime.now(timezone.utc).year
            venue = item.get("venue", "Semantic Scholar")
            abstract = (item.get("abstract") or "")[:400]
            authors_list = item.get("authors", [])
            authors = ", ".join(a.get("name", "") for a in authors_list[:3])
            ext_ids = item.get("externalIds", {})
            if ext_ids.get("ArXiv"):
                paper_url = f"https://arxiv.org/abs/{ext_ids['ArXiv']}"
            elif ext_ids.get("DOI"):
                paper_url = f"https://doi.org/{ext_ids['DOI']}"
            else:
                paper_url = ""
            if not paper_url:
                continue
            papers.append(PaperEntry(
                title=title,
                authors=authors,
                year=year,
                venue=venue,
                url=paper_url,
                abstract=abstract,
                key_finding=abstract[:200],
                relevance_score=0.0,
                recency_score=0.0,
            ))
        return papers

    def _deduplicate(self, papers: list) -> list:
        seen = self.memory.get_known_paper_hashes() if self.memory else set()
        unique = []
        for p in papers:
            h = _sha256(p.url)
            if h not in seen:
                seen.add(h)
                unique.append(p)
        return unique

    def _append_to_brain(self, papers: list) -> int:
        if not papers:
            return 0
        if not KNOWLEDGE_BRAIN_PATH.exists():
            logger.warning("SECOND-KNOWLEDGE-BRAIN.md not found at %s", KNOWLEDGE_BRAIN_PATH)
            return 0

        new_count = 0
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        rows = []
        for p in papers:
            if self.memory and self.memory.is_known_paper(p.url):
                continue
            title_safe = p.title.replace("|", "/")[:80]
            authors_safe = p.authors[:50]
            finding_safe = p.key_finding.replace("|", "/")[:120]
            rows.append(
                f"| {title_safe} | {authors_safe} | {p.year} | {p.venue} | "
                f"[Link]({p.url}) | {finding_safe} | Weather/Disaster domain |"
            )
            if self.memory:
                self.memory.mark_paper_known(p.url, p.title)
            new_count += 1

        if not rows:
            return 0

        # Append rows to the Key Research Papers table in SECOND-KNOWLEDGE-BRAIN.md
        content = KNOWLEDGE_BRAIN_PATH.read_text(encoding="utf-8")
        table_marker = "| Title | Authors | Year | Venue | Link | Key Finding | Relevance |"
        if table_marker in content:
            insert_idx = content.rfind("\n", 0, content.find(table_marker)) + 1
            # Find end of table
            table_start = content.find(table_marker)
            after_table = content.find("\n\n", table_start)
            if after_table == -1:
                after_table = len(content)
            new_rows_text = "\n".join(rows) + "\n"
            content = content[:after_table] + "\n" + new_rows_text + content[after_table:]
        else:
            # Append new section
            content += "\n\n## Auto-Crawled Papers\n"
            content += table_marker + "\n|---|---|---|---|---|---|---|\n"
            content += "\n".join(rows) + "\n"

        # Append to knowledge update log
        log_entry = f"\n### {now_str} — Auto-crawl: {new_count} new papers added\n"
        log_entry += f"Sources: ArXiv ({', '.join(self.arxiv_categories)}), Semantic Scholar.\n"
        log_entry += f"Total papers appended: {new_count}.\n"

        if "## Knowledge Update Log" in content:
            log_idx = content.find("## Knowledge Update Log") + len("## Knowledge Update Log")
            content = content[:log_idx] + "\n" + log_entry + content[log_idx:]
        else:
            content += "\n## Knowledge Update Log\n" + log_entry

        KNOWLEDGE_BRAIN_PATH.write_text(content, encoding="utf-8")
        logger.info("Appended %d new papers to SECOND-KNOWLEDGE-BRAIN.md", new_count)
        return new_count

    def start_scheduled(self):
        """Start APScheduler weekly background job."""
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            from apscheduler.triggers.cron import CronTrigger
            scheduler = BackgroundScheduler()
            ku_config = self.config
            scheduler.add_job(
                lambda: asyncio.run(self.run_update()),
                CronTrigger(
                    day_of_week=ku_config.get("schedule_day", "sun"),
                    hour=ku_config.get("schedule_hour", 2),
                    minute=ku_config.get("schedule_minute", 0),
                ),
                id="knowledge_update_job",
                replace_existing=True,
            )
            scheduler.start()
            logger.info("Knowledge updater scheduled: weekly on Sunday 02:00")
            return scheduler
        except ImportError:
            logger.warning("APScheduler not installed — auto-update disabled")
            return None


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    from agent.memory.memory_manager import MemoryManager
    mem = MemoryManager()
    import yaml
    cfg_path = Path(__file__).parent.parent / "config" / "agent_config.yaml"
    config = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
    updater = KnowledgeUpdater(config.get("knowledge_updater", {}), mem)
    result = asyncio.run(updater.run_update())
    print(f"Done: {result['new_papers']} new papers. Total: {result['total_known']}.")
