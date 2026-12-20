// CME434 — Safranbolu land valuation: Google Earth Engine script (Code Editor, code.earthengine.google.com)
// 1) Shows a recent Sentinel-2 RGB image of the study area and annotates its date.
// 2) Computes the same remote-sensing features used by the project (NDVI, NDBI, MNDWI, elevation, slope,
//    WorldCover shares, GHSL built-up change, VIIRS night lights) and exports their mean around each listing.
// GEE is used only for exploration / documentation. The web application does NOT call GEE: it uses the
// same layers stored on its own backend (data/layers/features.tif).

// Study area: Safranbolu district (FAO GAUL level 2)
var district = ee.FeatureCollection('FAO/GAUL/2015/level2')
  .filter(ee.Filter.and(ee.Filter.eq('ADM1_NAME', 'Karabuk'), ee.Filter.eq('ADM2_NAME', 'Safranbolu')));
var aoi = district.geometry();
Map.centerObject(aoi, 10);
Map.addLayer(ee.Image().paint(district, 0, 2), {palette: ['black']}, 'Safranbolu boundary');

// --- 1. Sentinel-2 RGB (least cloudy image of Oct 2026; the project uses 2026-10-22)
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi)
  .filterDate('2026-10-01', '2026-11-01')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10));
var day = ee.Date(s2.sort('CLOUDY_PIXEL_PERCENTAGE').first().get('system:time_start'));
var img = s2.filterDate(day, day.advance(1, 'day')).mosaic().clip(aoi);
var dateStr = day.format('YYYY-MM-dd');
print('Sentinel-2 image date:', dateStr);
Map.addLayer(img, {bands: ['B4', 'B3', 'B2'], min: 0, max: 2500, gamma: 1.2}, 'Sentinel-2 RGB');

// date annotation on the map
var label = ui.Label('Sentinel-2 L2A RGB — Safranbolu — image date: ...', {fontWeight: 'bold', fontSize: '16px'});
dateStr.evaluate(function (d) { label.setValue('Sentinel-2 L2A RGB — Safranbolu — image date: ' + d); });
Map.add(ui.Panel([label], null, {position: 'top-center'}));

// --- 2. Feature images
var ndvi = img.normalizedDifference(['B8', 'B4']).rename('ndvi');
var ndbi = img.normalizedDifference(['B11', 'B8']).rename('ndbi');
var mndwi = img.normalizedDifference(['B3', 'B11']).rename('mndwi');
var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().rename('elevation');
var slope = ee.Terrain.slope(dem.setDefaultProjection('EPSG:4326', null, 30)).rename('slope');
var wc = ee.ImageCollection('ESA/WorldCover/v200').first();
var built = wc.eq(50).rename('built_share_wc'), tree = wc.eq(10).rename('tree_share'), crop = wc.eq(40).rename('crop_share');
var ghsl20 = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_S/2020').divide(10000).rename('built_share_ghsl');
var ghsl00 = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_S/2000').divide(10000);
var bchange = ghsl20.subtract(ghsl00).rename('built_change');
var viirs = ee.ImageCollection('NOAA/VIIRS/DNB/ANNUAL_V22').sort('system:time_start', false).first()
  .select('average').rename('viirs');

var stack = ee.Image.cat([ndvi, ndbi, mndwi, dem, slope, built, tree, crop, ghsl20, bchange, viirs]);
Map.addLayer(ndvi, {min: 0, max: 0.9, palette: ['brown', 'yellow', 'green']}, 'NDVI', false);

// --- 3. Mean of each feature in a 150 m buffer around every listing point
// Upload data/processed/value_points.geojson (or .shp) as an asset and set its path here:
var points = ee.FeatureCollection('projects/YOUR_PROJECT/assets/value_points');
var buffered = points.map(function (f) { return f.buffer(150); });
var table = stack.reduceRegions({collection: buffered, reducer: ee.Reducer.mean(), scale: 10, tileScale: 4});
Export.table.toDrive({collection: table, description: 'safranbolu_gee_features', fileFormat: 'CSV'});
Export.image.toDrive({image: img.select(['B4', 'B3', 'B2']), description: 'Safranbolu_RGB', region: aoi,
                      scale: 10, crs: 'EPSG:32636', maxPixels: 1e10});
