/** Checks a value against the parts of JSON Schema that schema.js uses. Returns what is wrong in plain words, or null. */
export function findProblem(schema, value, path = '') {
  const name = path ? `"${path}"` : 'The value';
  const at = (key) => (path ? `${path}.${key}` : key);
  switch (schema.type) {
    case 'number':
    case 'integer': {
      const { minimum = -Infinity, maximum = Infinity } = schema;
      const kind = schema.type === 'integer' ? 'a whole number' : 'a number';
      if (Number.isFinite(value) && value >= minimum && value <= maximum && (schema.type === 'number' || Number.isInteger(value))) return null;
      return `${name} must be ${kind}${Number.isFinite(minimum) ? ` from ${minimum} to ${maximum}` : ''}.`;
    }
    case 'string':
      if (typeof value !== 'string') return `${name} must be text.`;
      if (schema.enum && !schema.enum.includes(value)) return `${name} must be one of: ${schema.enum.join(', ')}.`;
      if (schema.pattern && !new RegExp(schema.pattern).test(value)) return `${name} must be a color like "#8a6a3a".`;
      if (value.length > (schema.maxLength ?? Infinity)) return `${name} may have at most ${schema.maxLength} characters.`;
      return null;
    case 'array': {
      if (!Array.isArray(value)) return `${name} must be a list.`;
      const { minItems = 0, maxItems = Infinity } = schema;
      if (value.length < minItems || value.length > maxItems) return `${name} must have ${minItems === maxItems ? minItems : `${minItems} to ${maxItems}`} items.`;
      for (let i = 0; i < value.length; i++) {
        const problem = findProblem(schema.items, value[i], `${path}[${i}]`);
        if (problem) return problem;
      }
      return null;
    }
    case 'object': {
      if (!value || typeof value !== 'object' || Array.isArray(value)) return `${name} must be an object.`;
      for (const key of schema.required || []) if (!Object.hasOwn(value, key)) return `"${at(key)}" is missing.`;
      for (const [key, v] of Object.entries(value)) {
        const rule = Object.hasOwn(schema.properties, key) ? schema.properties[key] : null;
        if (!rule) return `Unknown setting "${at(key)}".`;
        const problem = findProblem(rule, v, at(key));
        if (problem) return problem;
      }
      return null;
    }
    default:
      return null;
  }
}
