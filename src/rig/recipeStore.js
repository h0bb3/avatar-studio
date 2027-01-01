/**
 * Avatar recipes: a whole avatar as settings, small enough to read (the format is `recipeSchema` in api/schema.js).
 * A recipe has the shape of a preset, and what it leaves out gets the usual value. It never holds photos, or skin
 * taken from photos.
 */

import { RECIPE_FORMAT, RECIPE_NAME, RECIPE_VERSION, recipeSchema } from '../api/schema.js';
import { findProblem } from '../api/validate.js';

/** What `value` has that `schema` knows, within its limits, so that a saved recipe can always be read again. */
function pick(schema, value, toHex) {
  switch (schema.type) {
    case 'number':
    case 'integer': {
      if (!Number.isFinite(value)) return undefined;
      const { minimum = -Infinity, maximum = Infinity } = schema;
      const v = Math.min(maximum, Math.max(minimum, value));
      return schema.type === 'integer' ? Math.round(v) : Number(v.toFixed(5));
    }
    case 'string':
      if (typeof value !== 'string') return undefined;
      if (schema.enum) return schema.enum.includes(value) ? value : undefined;
      return schema.pattern ? toHex(value) : value;
    case 'array': {
      if (!Array.isArray(value)) return undefined;
      const list = value.slice(0, schema.maxItems).map((v) => pick(schema.items, v, toHex));
      return list.length < (schema.minItems ?? 0) || list.includes(undefined) ? undefined : list;
    }
    default: {
      const out = {};
      for (const [key, rule] of Object.entries(schema.properties)) {
        const v = pick(rule, value?.[key], toHex);
        if (v !== undefined) out[key] = v;
      }
      return out;
    }
  }
}

/** Zeros say nothing in these parts, so a recipe goes without them. */
const QUIET = ['identityDetail', 'restingFace', 'expressions', 'headPose', 'gaze'];

/** @param toHex turns any color the studio understands into "#rrggbb" */
export function captureRecipe(name, avatar, expressionNames, toHex) {
  const recipe = { ...pick(recipeSchema(expressionNames), avatar, toHex), format: RECIPE_FORMAT, version: RECIPE_VERSION, name: name.slice(0, RECIPE_NAME) };
  for (const key of QUIET) {
    if (Array.isArray(recipe[key])) {
      if (recipe[key].every((v) => !v)) delete recipe[key];
    } else if (recipe[key]) {
      recipe[key] = Object.fromEntries(Object.entries(recipe[key]).filter(([, v]) => v));
      if (!Object.keys(recipe[key]).length) delete recipe[key];
    }
  }
  const { format, version, name: called, ...settings } = recipe;
  return { format, version, name: called, ...settings };
}

/** Reads a recipe from JSON text or an object. Throws with what is wrong, and never changes anything. */
export function readRecipe(input, expressionNames) {
  let recipe = input;
  if (typeof input === 'string') {
    try {
      recipe = JSON.parse(input);
    } catch {
      throw new Error('This is not a JSON file.');
    }
  }
  if (recipe?.format !== RECIPE_FORMAT) throw new Error(`This is not an avatar recipe ("format" must be "${RECIPE_FORMAT}").`);
  if (recipe.version > RECIPE_VERSION) throw new Error('This recipe was made by a newer version of Avatar Studio.');
  recipe = asToday(structuredClone(recipe));
  const problem = findProblem(recipeSchema(expressionNames), recipe);
  if (problem) throw new Error(problem);
  return recipe;
}

// The age slider of versions 1 and 2, one step in the modes of `identityDetail`
const OLD_AGE = [
  0.217, 0.394, 0.907, -0.627, -0.037, -0.412, 0.003, 0.208, 1.137, 1.257, -0.634, 0.348,
  0.999, -0.815, 0.003, 0.586, 0.075, -0.561, -0.19, 0.035, -0.025, -0.471, -0.003, 0.577,
  -0.003, 0.47, -0.015, 0, 0.75, -0.008, -0.905, 0.158, 0.172, 0.002, 0.11, 0.113,
  0.001, 0.619, -0.283, -0.003, 0.594, -0.261, -0, 0.181, 0.286, -0.092, 0.002, -0.527,
  0.137, 0.16, -0, -0.154, 0, -0.177, 0.03, -0.178, 0.103, -0, 0.117, 0.153,
  -0.056, -0.014, -0, -0.131, 0.341, 0.357, 0.384, 0.134,
];

/**
 * A recipe of an earlier version, said as today's.
 * Version 1 had 64 numbers of detail: the lips now have four modes of their own after them. Its gender slider was
 * drawn by hand and reached a third of the way to the average woman or man; today's is learned and reaches it at 1.
 * The faces it made are not kept exactly: lips and sex were what was wrong with them.
 * Version 2 had an age slider drawn by hand, that hardly made anybody older. Today's is learned and changes the skin too.
 * A face fitted to photos keeps its shape: what age did to it moves into the detail. Other faces keep the number, and
 * now look it.
 * Version 3 had hardly any bow in the upper lip and no groove above it. A face fitted to photos keeps the mouth it had (the
 * last number of the detail says so, see sliders.js), and its two new sliders work from there. Other faces get both.
 */
function asToday(recipe) {
  if (recipe.version === 1) {
    if (Array.isArray(recipe.identityDetail) && recipe.identityDetail.length === 64) recipe.identityDetail.push(0, 0, 0, 0);
    const gender = recipe.identity?.gender;
    if (typeof gender === 'number') recipe.identity.gender = Math.max(-1, Math.min(1, 2 * gender));
    recipe.version = 2;
  }
  if (recipe.version === 2) {
    const age = recipe.identity?.age;
    if (typeof age === 'number' && Array.isArray(recipe.identityDetail)) {
      recipe.identityDetail = recipe.identityDetail.map((v, k) => Math.max(-4, Math.min(4, v + age * (OLD_AGE[k] ?? 0))));
      recipe.identity.age = 0;
    }
    recipe.version = 3;
  }
  if (recipe.version === 3) {
    if (Array.isArray(recipe.identityDetail) && recipe.identityDetail.length === 68) recipe.identityDetail.push(0, 0, 1);
    recipe.version = 4;
  }
  return recipe;
}

/** "Anna Öberg" -> "avatar-recipe-anna-öberg.json" */
export function recipeFileName(name) {
  const slug = name.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-|-$/g, '');
  return `avatar-recipe-${slug || 'avatar'}.json`;
}

/**
 * Recipes kept in this browser, one per name. Read anew every time, since another tab may have saved meanwhile.
 * Saving throws when the browser keeps nothing: a recipe that only seems saved is worse than none.
 */
export function createRecipeStore(storageKey = 'avatar-studio.recipes.v1') {
  function list() {
    try {
      const { recipes } = JSON.parse(localStorage.getItem(storageKey));
      return recipes.filter((r) => typeof r?.name === 'string');
    } catch {
      return []; // nothing saved yet, or no storage
    }
  }

  function write(recipes) {
    try {
      localStorage.setItem(storageKey, JSON.stringify({ version: 1, recipes }));
    } catch {
      throw new Error('This browser has no room or does not let the page save. Use Export JSON instead.');
    }
  }

  return {
    list,
    get: (name) => list().find((r) => r.name === name) ?? null,
    /** Returns true when it replaced a recipe with the same name. */
    save(recipe) {
      const recipes = list();
      const at = recipes.findIndex((r) => r.name === recipe.name);
      if (at < 0) recipes.push(recipe);
      else recipes[at] = recipe;
      write(recipes);
      return at >= 0;
    },
    remove: (name) => write(list().filter((r) => r.name !== name)),
  };
}
