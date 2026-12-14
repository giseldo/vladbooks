import content from "./generated/content.json";
import config from "../SITE_CONFIG.json";
import { quizFor } from './quizzes';
import { practiceFor, type PracticeSection } from './practice';

export type Language = "ru" | "en" | "pt-BR";
export type CourseKey = "modern-llms" | "rl-for-llm" | "information-theory-for-ml";
export type CourseModule = { id: string; module_key: string; position: number; title: string; content_file: string; content_hash: string; characters: number; image_count: number };
export type Course = Omit<typeof content.courses[number], "language" | "course_key" | "modules"> & { language: Language; course_key: CourseKey; modules: CourseModule[] };
export type PageSection = 'tests' | PracticeSection;
export type PageRoute = { language: Language; courseKey: CourseKey | null; moduleKey: string | null; section?: PageSection; notFound?: boolean };
export const courses = content.courses as Course[];
export const siteOrigin = config.origin;

export function buildLocation(language: Language, course: string | null = null, module: string | null = null, section?: PageSection) {
  const prefix = language === "ru" ? "/ru/" : language === "pt-BR" ? "/pt-br/" : "/";
  return `${prefix}${course ? `courses/${course}/${module ? `${module}/${section ? `${section}/` : ''}` : ""}` : ""}`;
}

export function parseUrl(url: URL): PageRoute {
  const parts = url.pathname.split("/").filter(Boolean);
  const language: Language = parts[0] === "ru" ? "ru" : parts[0]?.toLowerCase() === "pt-br" ? "pt-BR" : "en";
  if (language !== "en") parts.shift();
  if (parts.at(-1) === "index.html") parts.pop();
  if (!parts.length) {
    const legacyLanguage = url.searchParams.get("lang");
    const selectedLanguage = legacyLanguage === "en" || legacyLanguage === "ru" || legacyLanguage === "pt-BR" ? legacyLanguage : language;
    const courseKey = url.searchParams.get("course") as CourseKey | null;
    const moduleKey = url.searchParams.get("module");
    const course = courses.find(c => c.language === selectedLanguage && c.course_key === courseKey);
    if (courseKey && !course || moduleKey && !course?.modules.some(m => m.module_key === moduleKey)) {
      return { language: selectedLanguage, courseKey: null, moduleKey: null, notFound: true };
    }
    // Earlier course-only links opened the first lecture, rather than an overview.
    return { language: selectedLanguage, courseKey, moduleKey: moduleKey ?? course?.modules[0]?.module_key ?? null };
  }
  const course = courses.find(c => c.language === language && c.course_key === parts[1]);
  const validSection = !parts[3] || (parts[3] === 'tests' ? Boolean(quizFor(course?.course_key ?? null,parts[2],language)) : Boolean(practiceFor(course?.course_key ?? null,parts[2],language,parts[3])));
  if (parts[0] !== "courses" || parts.length > 4 || !course || parts[2] && !course.modules.some(m => m.module_key === parts[2]) || !validSection) {
    return { language, courseKey: null, moduleKey: null, notFound: true };
  }
  return { language, courseKey: course.course_key, moduleKey: parts[2] ?? null, ...(parts[3] ? { section: parts[3] as PageSection } : {}) };
}

export function pageMetadata(route: PageRoute) {
  const course = courses.find(c => c.language === route.language && c.course_key === route.courseKey);
  const lecture = course?.modules.find(m => m.module_key === route.moduleKey);
  const ru = route.language === "ru";
  const pt = route.language === "pt-BR";
  const sectionTitle = route.section === 'tests' ? (ru ? 'тесты с проверкой ответов' : pt ? 'testes com correção' : 'quizzes and answer checking') : route.section === 'exercises' ? (ru ? 'упражнения с решениями' : pt ? 'exercícios resolvidos' : 'exercises and worked solutions') : route.section === 'notebooks' ? (ru ? 'ноутбуки' : 'notebooks') : '';
  const title = route.notFound ? (ru ? "Страница не найдена" : pt ? "Página não encontrada" : "Page not found")
    : lecture ? `${lecture.title}${sectionTitle ? ` — ${sectionTitle}` : ''} · ${course!.title} · ${ru ? "Влад Куликов" : "Vlad Kulikov"}`
    : course ? `${course.title} — ${ru ? "курс и оглавление" : pt ? "curso e conteúdo" : "course and contents"} · ${ru ? "Влад Куликов" : "Vlad Kulikov"}`
    : ru ? "Открытые курсы Влада Куликова" : pt ? "Cursos abertos de Vlad Kulikov" : "Vlad Kulikov Open Courses";
  const description = lecture && route.section === 'exercises' ? (ru ? `${lecture.title}. Упражнения курса «${course!.title}» с раскрываемыми ответами, подробными решениями и программными примерами.` : `${lecture.title}. ${course!.title} exercises with expandable answers, worked solutions, and code examples.`) : lecture && route.section === 'notebooks' ? (ru ? `${lecture.title}. Ноутбуки курса «${course!.title}»: пояснения, исходный код, оригинальные файлы для скачивания.` : `${lecture.title}. ${course!.title} notebooks: explanations, source code, and original files to download.`) : lecture && route.section === 'tests' ? (ru ? `${lecture.title}. Тестовые вопросы курса «${course!.title}»: проверка ответов и авторские пояснения на русском и английском.` : `${lecture.title}. ${course!.title} quiz questions with answer checking and author explanations in English and Russian.`) : lecture ? (ru
    ? `${lecture.title}. ${course!.title}: открытая лекция Влада Куликова с математическими формулами и иллюстрациями.`
    : pt ? `${lecture.title}. ${course!.title}: módulo aberto de Vlad Kulikov com fórmulas matemáticas e ilustrações.`
    : `${lecture.title}. ${course!.title}: an open lecture by Vlad Kulikov with mathematical formulas and illustrations.`)
    : course ? course.description
    : ru ? "Три углублённых AI/ML-курса на русском и английском: Modern LLMs, RL для LLM и теория информации для машинного обучения."
    : pt ? "Três cursos avançados de IA/ML em português brasileiro: Modern LLMs, RL para LLMs e Teoria da Informação para Aprendizado de Máquina."
    : "Three in-depth AI/ML courses in English and Russian: Modern LLMs, RL for LLM, and Information Theory for Machine Learning.";
  const path = buildLocation(route.language, route.courseKey, route.moduleKey, route.section);
  return { title, description, path, canonical: `${siteOrigin}${path}`, language: route.language,
    en: `${siteOrigin}${buildLocation("en", route.courseKey, route.moduleKey, route.section)}`,
    ru: `${siteOrigin}${buildLocation("ru", route.courseKey, route.moduleKey, route.section)}`,
    "pt-BR": `${siteOrigin}${buildLocation("pt-BR", route.courseKey, route.moduleKey, undefined)}`,
    image: `${siteOrigin}/og.png`, notFound: Boolean(route.notFound) };
}

export function updatePageMetadata(route: PageRoute) {
  const meta = pageMetadata(route);
  document.documentElement.lang = route.language;
  document.title = meta.title;
  const set = (selector: string, attribute: string, value: string) => document.querySelector(selector)?.setAttribute(attribute, value);
  set('meta[name="description"]', "content", meta.description);
  set('link[rel="canonical"]', "href", meta.canonical);
  for (const lang of ["en", "ru", "pt-BR", "x-default"]) set(`link[hreflang="${lang}"]`, "href", lang === "ru" ? meta.ru : lang === "pt-BR" ? meta["pt-BR"] : meta.en);
  for (const prefix of ["og", "twitter"]) {
    const attr = prefix === "og" ? "property" : "name";
    for (const field of ["title", "description", "image"] as const) set(`meta[${attr}="${prefix}:${field}"]`, "content", meta[field]);
  }
  set('meta[property="og:url"]', "content", meta.canonical);
  set('meta[property="og:locale"]', "content", route.language === "pt-BR" ? "pt_BR" : route.language === "ru" ? "ru_RU" : "en_US");
  set('meta[property="og:locale:alternate"]', "content", route.language === "ru" ? "en_US" : route.language === "pt-BR" ? "en_US" : "ru_RU");
}
