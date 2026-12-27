// loaded in the head, before the page is drawn, so the saved theme and language don't flash
{
  let theme, language;
  try {
    theme = localStorage.getItem("theme");
    language = localStorage.getItem("language");
  } catch {}
  if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
  // the first visit follows the browser
  if (!language) language = navigator.language;
  document.documentElement.lang = /^pt\b/i.test(language) ? "pt-BR" : "en";
}
