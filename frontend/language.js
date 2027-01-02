// The English texts of the page stay in index.html; only the ones created by app.js are here.
const messages = {
  en: {
    searching: "Sniffing through the shelves…",
    writing: "Writing the reason…",
    found: (count) => `${count} ${count === 1 ? "book" : "books"} close to your description`,
    nothing: "No books match these filters. Try a wider year range or any genre.",
    failed: "The search didn’t go through. Check your connection and try again.",
    rated: (rating) => `Rated ${rating} of 5`,
    pages: (count) => `${count} pages`,
    more: "Read more",
    less: "Read less",
    categories: {},
  },
  "pt-BR": {
    searching: "Farejando as estantes…",
    writing: "Escrevendo o motivo…",
    found: (count) => `${count} ${count === 1 ? "livro parecido" : "livros parecidos"} com o que você descreveu`,
    nothing: "Nenhum livro combina com esses filtros. Tente um período maior ou qualquer gênero.",
    failed: "A busca não funcionou. Confira sua conexão e tente de novo.",
    rated: (rating) => `Nota ${rating} de 5`,
    pages: (count) => `${count}\u00a0págs.`,
    more: "Ler mais",
    less: "Ler menos",
    categories: {
      "Fiction": "Ficção",
      "Nonfiction": "Não ficção",
      "Children's Fiction": "Ficção infantil",
      "Children's Nonfiction": "Não ficção infantil",
    },
  },
};

// English text in index.html -> Portuguese
const portuguese = {
  "Switch between light and dark": "Alternar entre claro e escuro",
  "Dark mode": "Modo escuro",
  "Switch to Portuguese": "Mudar para inglês",
  "What do you feel like reading?": "O que você quer ler?",
  "Describe a plot, a subject or a feeling and get five books.":
    "Descreva um enredo, um assunto ou um sentimento e receba cinco livros.",
  "Describe the book you want": "Descreva o livro que você quer",
  "A detective story set in a small village": "Um robô solitário aprendendo a ser humano",
  "Genre": "Gênero",
  // short, so that the three filters fit side by side on a phone
  "Any genre": "Gênero",
  ...messages["pt-BR"].categories,
  "Mood": "Humor",
  "Any mood": "Humor",
  "Joyful": "Alegre",
  "Suspenseful": "Tenso",
  "Sad": "Triste",
  "Surprising": "Surpreendente",
  "Angry": "Com raiva",
  "Publication year": "Ano de publicação",
  "Any year": "Ano",
  "Since 2020": "Desde 2020",
  "Since 2015": "Desde 2015",
  "Since 2010": "Desde 2010",
  "Find books": "Buscar livros",
  "Requests in Portuguese go to an AI server and are saved with the answer, to check the quality. Don’t write personal data.":
    "Seu pedido vai para um servidor de IA e fica gravado com a resposta, para acompanhar a qualidade. Não escreva dados pessoais.",
  "About this project": "Sobre este projeto",
  "A rat holding up an open book": "Um rato segurando um livro aberto",
  "See the repo on GitHub": "Ver o repositório no GitHub",
};

const root = document.documentElement;
const attributes = ["aria-label", "title", "placeholder"];
// every text of the page that has a translation, with the way to change it
const texts = [];

for (const element of document.querySelectorAll("body *")) {
  for (const name of attributes) {
    const english = element.getAttribute(name);
    if (english in portuguese) texts.push([english, (text) => element.setAttribute(name, text)]);
  }
  const english = element.textContent.trim();
  if (!element.children.length && english in portuguese) {
    texts.push([english, (text) => { element.textContent = text; }]);
  }
}

function showTexts() {
  for (const [english, change] of texts) {
    change(root.lang === "en" ? english : portuguese[english]);
  }
}

export function getLanguage() {
  return root.lang;
}

export function getMessages() {
  return messages[root.lang];
}

export function switchLanguage() {
  root.lang = root.lang === "en" ? "pt-BR" : "en";
  // storage can be blocked; the choice then lasts until the page is closed
  try { localStorage.setItem("language", root.lang); } catch {}
  showTexts();
}

// the total is updated only in the English text
const count = Number(document.querySelector("#book-count").textContent.replaceAll(",", ""));
document.querySelector("#book-count-pt").textContent = count.toLocaleString("pt-BR");
showTexts();
