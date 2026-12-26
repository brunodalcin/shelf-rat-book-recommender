// loaded in the head, before the page is drawn, so the saved theme doesn't flash
try {
  const theme = localStorage.getItem("theme");
  if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
} catch {}
