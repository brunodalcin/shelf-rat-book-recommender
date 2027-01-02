import { getLanguage, getMessages, switchLanguage } from "./language.js";

const main = document.querySelector("main");
const conversation = document.querySelector("#conversation");
const form = document.querySelector("#composer");
const queryInput = document.querySelector("#query");
const categoryInput = document.querySelector("#category");
const moodInput = document.querySelector("#mood");
const yearInput = document.querySelector("#year");
const submitButton = form.querySelector("button");
const bookTemplate = document.querySelector("#book-template");
const themeButton = document.querySelector("#theme");
const languageButton = document.querySelector("#language");
const systemDark = matchMedia("(prefers-color-scheme: dark)");

function isDark() {
  const { theme } = document.documentElement.dataset;
  return theme ? theme === "dark" : systemDark.matches;
}

function updateThemeButton() {
  themeButton.setAttribute("aria-pressed", String(isDark()));
}

themeButton.addEventListener("click", () => {
  const theme = isDark() ? "light" : "dark";
  document.documentElement.dataset.theme = theme;
  // storage can be blocked; the theme then lasts until the page is closed
  try { localStorage.setItem("theme", theme); } catch {}
  updateThemeButton();
});
systemDark.addEventListener("change", updateThemeButton);
updateThemeButton();

// draws the current status and books again when the language changes
let redraw = () => {};

languageButton.addEventListener("click", () => {
  switchLanguage();
  redraw();
});

function startTurn(query) {
  const turn = document.createElement("section");
  turn.className = "turn";
  const heading = document.createElement("h2");
  heading.textContent = query;
  heading.title = query;
  const status = document.createElement("p");
  status.className = "status";
  turn.append(heading, status);
  // a new search replaces the previous one
  conversation.replaceChildren(turn);
  redraw = () => { status.textContent = getMessages().searching; };
  redraw();
  return { turn, status };
}

function renderRating(element, rating) {
  if (!rating) {
    element.remove();
    return;
  }
  const label = rating.toLocaleString(getLanguage(), { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  // a 3.85 rating lights three stars and 85% of the fourth
  element.querySelector(".stars").style.setProperty("--fill", `${rating / 5 * 100}%`);
  element.querySelector(".stars").setAttribute("aria-label", getMessages().rated(label));
  element.querySelector(".score").textContent = label;
}

function renderBook(book) {
  const item = bookTemplate.content.firstElementChild.cloneNode(true);
  const cover = item.querySelector(".cover");
  cover.firstElementChild.textContent = book.title;

  if (book.thumbnail) {
    const image = new Image();
    image.alt = "";
    image.referrerPolicy = "no-referrer";
    // the title stays as the cover until the image is ready, or if it fails
    image.onload = () => cover.replaceChildren(image);
    image.src = book.thumbnail;
  }

  const title = item.querySelector("h3");
  title.textContent = book.title;
  title.title = book.title;
  renderRating(item.querySelector(".rating"), book.average_rating);
  item.querySelector(".authors").textContent = book.authors.join(", ");
  item.querySelector(".details").textContent = [
    getMessages().categories[book.category] ?? book.category,
    book.published_year,
    book.num_pages && getMessages().pages(book.num_pages),
  ].filter(Boolean).join(" · ");
  const description = item.querySelector(".description");
  // books added recently may not have a translation yet
  const translated = getLanguage() === "pt-BR" && book.description_pt;
  description.textContent = translated || book.description;
  description.lang = translated ? "pt-BR" : "en";
  return item;
}

function setUpReadMore(item) {
  const description = item.querySelector(".description");
  const button = item.querySelector(".more");
  button.textContent = getMessages().more;
  // the text may start or stop fitting when the window changes size
  new ResizeObserver(() => {
    if (description.classList.contains("open")) return;
    button.hidden = description.scrollHeight <= description.clientHeight + 1;
  }).observe(description);
  button.addEventListener("click", () => {
    const open = description.classList.toggle("open");
    button.textContent = open ? getMessages().less : getMessages().more;
    button.setAttribute("aria-expanded", String(open));
  });
}

async function post(path, request, signal) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal,
  });
  if (!response.ok) throw new Error(`Request failed with status ${response.status}`);
  return response.json();
}

// cancels the reason of the previous search
let writing = new AbortController();

// the reason arrives after the books; without one, the page shows only the books
async function showReason(request, list) {
  const reason = document.createElement("p");
  reason.className = "reason";
  list.before(reason);
  const drawBooks = redraw;
  let text = null;
  const drawReason = () => { reason.textContent = text ?? getMessages().writing; };
  redraw = () => { drawBooks(); drawReason(); };
  drawReason();
  try {
    ({ text } = await post("/api/answer", request, writing.signal));
  } catch (error) {
    if (error.name !== "AbortError") console.error(error);
  }
  if (!text) {
    reason.remove();
    return;
  }
  reason.lang = "pt-BR";
  drawReason();
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = queryInput.value.trim();
  if (query.length < 3 || submitButton.disabled) return;

  writing.abort();
  writing = new AbortController();
  submitButton.disabled = true;
  main.classList.add("active");
  const { turn, status } = startTurn(query);
  turn.scrollIntoView();

  try {
    const request = {
      query,
      language: getLanguage() === "en" ? "en" : "pt",
      category: categoryInput.value || null,
      mood: moodInput.value || null,
      min_year: Number(yearInput.value) || null,
    };
    const { books } = await post("/api/recommendations", request);
    const list = document.createElement("ul");
    list.className = "books";
    turn.append(list);
    redraw = () => {
      list.replaceChildren(...books.map(renderBook));
      list.querySelectorAll(".book").forEach(setUpReadMore);
      status.textContent = books.length ? getMessages().found(books.length) : getMessages().nothing;
    };
    redraw();
    queryInput.value = "";
    // the API only writes in Portuguese
    if (books.length && request.language === "pt") showReason(request, list);
  } catch (error) {
    console.error(error);
    status.classList.add("error");
    redraw = () => { status.textContent = getMessages().failed; };
    redraw();
  } finally {
    submitButton.disabled = false;
    turn.scrollIntoView();
  }
});

queryInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});
