// The repository files a TypeScript file loads at run time: its relative imports, and what it takes by name from the index of a
// workspace package, followed to the file that defines it. Types load nothing and are left out. An import it cannot follow is an error.
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, normalize } from "node:path";
import ts from "typescript";

interface Entry {
  exports: Record<string, string>;
}

const parsed = new Map<string, ts.SourceFile>();
function parse(root: string, file: string): ts.SourceFile {
  const path = join(root, file);
  let source = parsed.get(path);
  if (source === undefined) parsed.set(path, (source = ts.createSourceFile(path, readFileSync(path, "utf8"), ts.ScriptTarget.Latest, true)));
  return source;
}

/** The file a specifier names; undefined for a module from outside the repository. */
function target(root: string, from: string, specifier: string): string | undefined {
  if (specifier.startsWith(".")) return normalize(join(dirname(from), specifier));
  const [, name, rest] = /^@areneon\/([^/]+)(\/.+)?$/.exec(specifier) ?? [];
  if (name === undefined) return undefined;
  const { exports } = JSON.parse(readFileSync(join(root, "packages", name, "package.json"), "utf8")) as Entry;
  const key = `.${rest ?? ""}`;
  const pattern = Object.keys(exports).find((k) => k === key || (k.endsWith("*") && key.startsWith(k.slice(0, -1))));
  if (pattern === undefined) throw new Error(`${from}: ${specifier} is no entry of its package`);
  const [before, after] = (exports[pattern] as string).split("*");
  return normalize(join("packages", name, after === undefined ? (before as string) : `${before}${key.slice(pattern.length - 1)}${after}`));
}

/** The names a statement takes from its module; "all" for a side effect or a namespace. */
function namesOf(statement: ts.ImportDeclaration | ts.ExportDeclaration): string[] | "all" {
  const clause = ts.isImportDeclaration(statement) ? statement.importClause : statement.exportClause;
  if (clause === undefined || ts.isNamespaceExport(clause)) return "all";
  if (ts.isNamedExports(clause)) return clause.elements.filter((e) => !e.isTypeOnly).map((e) => (e.propertyName ?? e.name).text);
  const bindings = clause.namedBindings;
  if (bindings !== undefined && ts.isNamespaceImport(bindings)) return "all";
  return [...(clause.name === undefined ? [] : ["default"]), ...(bindings?.elements ?? []).filter((e) => !e.isTypeOnly).map((e) => (e.propertyName ?? e.name).text)];
}

const typeOnly = (s: ts.ImportDeclaration | ts.ExportDeclaration): boolean => (ts.isImportDeclaration(s) ? s.importClause?.isTypeOnly === true : s.isTypeOnly);

/** The file that defines `name` of an index; the index itself when it defines the name. */
function definedIn(root: string, index: string, name: string): string | undefined {
  for (const s of parse(root, index).statements) {
    if (!ts.isExportDeclaration(s)) {
      const declared = ts.isVariableStatement(s) ? s.declarationList.declarations.map((d) => d.name.getText()) : ts.isFunctionDeclaration(s) || ts.isClassDeclaration(s) ? [s.name?.text] : [];
      if (declared.includes(name)) return index;
      continue;
    }
    if (s.moduleSpecifier === undefined || typeOnly(s)) continue;
    const file = target(root, index, (s.moduleSpecifier as ts.StringLiteral).text);
    if (file === undefined) continue;
    if (s.exportClause === undefined) {
      const found = file.endsWith(".ts") ? definedIn(root, file, name) : undefined;
      if (found !== undefined) return found;
    } else if (ts.isNamedExports(s.exportClause)) {
      const element = s.exportClause.elements.find((e) => e.name.text === name);
      if (element !== undefined) return definedIn(root, file, (element.propertyName ?? element.name).text) ?? file;
    }
  }
  return undefined;
}

export function localImports(root: string, file: string): string[] {
  const out = new Set<string>();
  const visit = (node: ts.Node): void => {
    if (ts.isCallExpression(node) && node.expression.kind === ts.SyntaxKind.ImportKeyword) {
      const argument = node.arguments[0];
      if (argument === undefined || !ts.isStringLiteral(argument)) throw new Error(`${file}: an import() whose module is computed`);
      const to = target(root, file, argument.text);
      if (to !== undefined) out.add(to);
    }
    ts.forEachChild(node, visit);
  };
  visit(parse(root, file));
  for (const s of parse(root, file).statements) {
    if (!(ts.isImportDeclaration(s) || ts.isExportDeclaration(s)) || s.moduleSpecifier === undefined || typeOnly(s)) continue;
    const to = target(root, file, (s.moduleSpecifier as ts.StringLiteral).text);
    if (to === undefined) continue;
    if (!existsSync(join(root, to))) throw new Error(`${file}: ${to} does not exist`);
    const names = namesOf(s);
    const entry = to.endsWith("/index.ts") || ((s.moduleSpecifier as ts.StringLiteral).text.startsWith("@") && to.endsWith(".ts"));
    if (!entry || names === "all") out.add(to);
    else
      for (const name of names) {
        const defined = definedIn(root, to, name);
        if (defined === undefined) throw new Error(`${file}: ${to} exports no ${name}`);
        out.add(defined);
      }
  }
  return [...out].sort();
}
