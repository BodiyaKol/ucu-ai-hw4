(function () {
  "use strict";

  function slugify(text, used) {
    const base = text.toLowerCase().trim()
      .replace(/[^\p{L}\p{N}\s-]/gu, "")
      .replace(/\s+/g, "-") || "section";
    let slug = base;
    let suffix = 2;
    while (used.has(slug)) slug = `${base}-${suffix++}`;
    used.add(slug);
    return slug;
  }

  function buildToc(article) {
    const headings = article.querySelectorAll("h2, h3");
    const list = document.getElementById("toc-list");
    const used = new Set();
    headings.forEach((heading) => {
      heading.id = slugify(heading.textContent, used);
      const item = document.createElement("li");
      item.className = `lvl-${heading.tagName[1]}`;
      const link = document.createElement("a");
      link.href = `#${heading.id}`;
      link.textContent = heading.textContent;
      item.appendChild(link);
      list.appendChild(item);
    });
    if (headings.length < 2) return;
    document.getElementById("toc").hidden = false;

    const links = new Map([...list.querySelectorAll("a")].map((link) => [link.hash.slice(1), link]));
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        links.forEach((link) => link.classList.remove("active"));
        links.get(entry.target.id)?.classList.add("active");
      });
    }, { rootMargin: "-90px 0px -70% 0px" });
    headings.forEach((heading) => observer.observe(heading));
  }

  function detectRepo() {
    const host = location.hostname.toLowerCase();
    if (!host.endsWith(".github.io")) return null;
    const owner = host.slice(0, -".github.io".length);
    const repo = location.pathname.split("/").filter(Boolean)[0] || host;
    return { owner, repo };
  }

  function formatDate(iso) {
    return new Date(iso).toLocaleString("en-GB", {
      timeZone: "Europe/Kyiv",
      day: "numeric", month: "short", year: "numeric",
      hour: "2-digit", minute: "2-digit",
    }) + " (Kyiv)";
  }

  async function loadLastPush() {
    const output = document.getElementById("last-push");
    const repo = detectRepo();
    if (!repo) {
      output.textContent = "n/a (local preview)";
      return;
    }
    const repoUrl = `https://github.com/${repo.owner}/${repo.repo}`;
    try {
      const response = await fetch(`https://api.github.com/repos/${repo.owner}/${repo.repo}`, {
        headers: { Accept: "application/vnd.github+json" },
      });
      if (!response.ok) throw new Error(response.status);
      const data = await response.json();
      const link = document.createElement("a");
      link.href = `${repoUrl}/commits/${data.default_branch}`;
      link.target = "_blank";
      link.rel = "noopener";
      link.textContent = formatDate(data.pushed_at);
      link.title = data.pushed_at;
      output.replaceChildren(link);
    } catch (error) {
      output.textContent = "unavailable";
    }
  }

  const article = document.getElementById("report-body");
  if (article) {
    buildToc(article);
    article.querySelectorAll("pre code").forEach((block) => window.hljs?.highlightElement(block));
    article.querySelectorAll("a[href^='http']").forEach((link) => {
      link.target = "_blank";
      link.rel = "noopener";
    });
    if (location.hash) {
      document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
    }
  }
  loadLastPush();
})();