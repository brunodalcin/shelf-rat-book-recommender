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

function startTurn(query) {
  const turn = document.createElement("section");
  turn.className = "turn";
  const heading = document.createElement("h2");
  heading.textContent = query;
  heading.title = query;
  const status = document.createElement("p");
  status.className = "status";
  status.textContent = "Sniffing through the shelves…";
  turn.append(heading, status);
  // a new search replaces the previous one
  conversation.replaceChildren(turn);
  return { turn, status };
}

function renderRating(element, rating) {
  if (!rating) {
    element.remove();
    return;
  }
  const label = rating.toFixed(1);
  // a 3.85 rating lights three stars and 85% of the fourth
  element.querySelector(".stars").style.setProperty("--fill", `${rating / 5 * 100}%`);
  element.querySelector(".stars").setAttribute("aria-label", `Rated ${label} of 5`);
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
    book.category,
    book.published_year,
    book.num_pages && `${book.num_pages} pages`,
  ].filter(Boolean).join(" · ");
  item.querySelector(".description").textContent = book.description;
  return item;
}

function setUpReadMore(item) {
  const description = item.querySelector(".description");
  const button = item.querySelector(".more");
  // the text may start or stop fitting when the window changes size
  new ResizeObserver(() => {
    if (description.classList.contains("open")) return;
    button.hidden = description.scrollHeight <= description.clientHeight + 1;
  }).observe(description);
  button.addEventListener("click", () => {
    const open = description.classList.toggle("open");
    button.textContent = open ? "Read less" : "Read more";
    button.setAttribute("aria-expanded", String(open));
  });
}

async function fetchBooks(request) {
  const response = await fetch("/api/recommendations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  if (!response.ok) throw new Error(`Request failed with status ${response.status}`);
  return (await response.json()).books;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = queryInput.value.trim();
  if (query.length < 3 || submitButton.disabled) return;

  submitButton.disabled = true;
  main.classList.add("active");
  const { turn, status } = startTurn(query);
  turn.scrollIntoView();

  try {
    const books = await fetchBooks({
      query,
      category: categoryInput.value || null,
      mood: moodInput.value || null,
      min_year: Number(yearInput.value) || null,
    });
    const list = document.createElement("ul");
    list.className = "books";
    list.append(...books.map(renderBook));
    turn.append(list);
    list.querySelectorAll(".book").forEach(setUpReadMore);
    status.textContent = books.length
      ? `${books.length} ${books.length === 1 ? "book" : "books"} close to your description`
      : "No books match these filters. Try a wider year range or any genre.";
    queryInput.value = "";
  } catch (error) {
    console.error(error);
    status.classList.add("error");
    status.textContent = "The search didn’t go through. Check your connection and try again.";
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
