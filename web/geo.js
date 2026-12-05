/* Almaty Air AI — к какому району относится точка (кнопка «Мой район»).
   Тот же алгоритм луча, что и airai/geo.py (по нему датчики привязываются к районам), поэтому браузер
   и сервер отвечают одинаково; совпадение проверяет тест test_js_and_python_agree_on_district.
   Координаты пользователя обрабатываются только здесь, в браузере, и никуда не отправляются.
   Работает и в браузере (window.AirGeo), и в Node (module.exports) — для теста. */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.AirGeo = api;
})(typeof self !== "undefined" ? self : this, () => {
  "use strict";

  // Луч из точки вправо: нечётное число пересечений с кольцом — точка внутри.
  function inRing(x, y, ring) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const [xi, yi] = ring[i];
      const [xj, yj] = ring[j];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-15) + xi) inside = !inside;
    }
    return inside;
  }

  // Полигон GeoJSON: внешнее кольцо и дыры.
  function inPolygon(x, y, poly) {
    if (!inRing(x, y, poly[0])) return false;
    for (let k = 1; k < poly.length; k++) if (inRing(x, y, poly[k])) return false;
    return true;
  }

  /** id района для точки (lat, lon) или null, если точка вне всех районов. */
  function districtOf(lat, lon, geojson) {
    for (const f of geojson.features) {
      const g = f.geometry;
      const polys = g.type === "Polygon" ? [g.coordinates] : g.coordinates;
      if (polys.some((p) => inPolygon(lon, lat, p))) return f.properties.id;
    }
    return null;
  }

  return { districtOf };
});
