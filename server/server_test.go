package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"image/png"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

// a store with one field f(lat, lon, lead) = lat + 0.1 lon + 100 lead on a 2-degree grid
func testStore(t *testing.T) *Store {
	dir := t.TempDir()
	nlat, nlon, nlead := 91, 180, 2
	b := make([]byte, 4*nlat*nlon*nlead)
	for k := 0; k < nlead; k++ {
		for j := 0; j < nlat; j++ {
			for i := 0; i < nlon; i++ {
				v := float32(-90+2*j) + 0.1*float32(2*i) + 100*float32(k)
				binary.LittleEndian.PutUint32(b[4*((k*nlat+j)*nlon+i):], math.Float32bits(v))
			}
		}
	}
	os.WriteFile(filepath.Join(dir, "f.f32"), b, 0o644)
	cat := map[string]any{"fields": []map[string]any{{
		"id": "f", "dataset": "test", "name": "F", "units": "u", "file": "f.f32", "nlat": nlat, "nlon": nlon,
		"leads_h": []int{0, 12}, "min": -90, "max": 190, "palette": "viridis", "lat0": -90, "dlat": 2,
	}}}
	j, _ := json.Marshal(cat)
	os.WriteFile(filepath.Join(dir, "catalog.json"), j, 0o644)
	s, err := LoadStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestBilinearValue(t *testing.T) {
	f := testStore(t).Fields["f"]
	for _, c := range [][3]float64{{10, 20, 0}, {-33.3, 101.7, 1}, {89, 300, 0}} {
		want := c[0] + 0.1*c[1] + 100*c[2]
		if got := f.Value(int(c[2]), c[0], c[1]); math.Abs(got-want) > 1e-3 {
			t.Errorf("Value(%v) = %v, want %v", c, got, want)
		}
	}
	// longitude wraps: 359 lies between the last column (358) and the first (0)
	if v := f.Value(0, 0, 359); math.Abs(v-(0.1*358*0.5+0)) > 1e-3 {
		t.Errorf("wrap: %v", v)
	}
}

func TestTileGeometry(t *testing.T) {
	lat, lon := TileLatLon(0, 0, 0, 128, 128)
	if math.Abs(lat) > 1e-9 || math.Abs(lon) > 1e-9 {
		t.Errorf("centre of tile 0/0/0 = %v, %v", lat, lon)
	}
	lat, _ = TileLatLon(0, 0, 0, 0, 0)
	if math.Abs(lat-85.0511) > 1e-3 {
		t.Errorf("top edge latitude %v", lat)
	}
	_, lon = TileLatLon(2, 3, 1, 256, 0)
	if math.Abs(lon-180) > 1e-9 {
		t.Errorf("right edge of x=3 at z=2: %v", lon)
	}
}

func TestHandlers(t *testing.T) {
	srv := httptest.NewServer(NewServer(testStore(t), ""))
	defer srv.Close()
	get := func(path string) *http.Response {
		r, err := http.Get(srv.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	r := get("/api/catalog")
	var cat struct{ Fields []Field }
	json.NewDecoder(r.Body).Decode(&cat)
	if len(cat.Fields) != 1 || cat.Fields[0].ID != "f" {
		t.Fatalf("catalog %+v", cat)
	}
	r = get("/api/value?field=f&lead=1&lat=10&lon=20")
	var v struct{ Value float64 }
	json.NewDecoder(r.Body).Decode(&v)
	if math.Abs(v.Value-112) > 1e-3 {
		t.Errorf("value %v", v.Value)
	}
	r = get("/tiles/f/0/1/1/0.png")
	var buf bytes.Buffer
	buf.ReadFrom(r.Body)
	img, err := png.Decode(&buf)
	if err != nil || img.Bounds().Dx() != 256 {
		t.Fatalf("tile: %v", err)
	}
	for path, code := range map[string]int{"/tiles/nope/0/0/0/0.png": 404, "/tiles/f/9/0/0/0.png": 400, "/tiles/f/0/2/4/0.png": 400, "/api/value?field=f&lead=0&lat=100&lon=0": 400} {
		if r := get(path); r.StatusCode != code {
			t.Errorf("%s: %d, want %d", path, r.StatusCode, code)
		}
	}
}

func TestPaletteEnds(t *testing.T) {
	if c := colorAt("diverging", 0.5); c.R != 247 || c.G != 247 {
		t.Errorf("diverging middle %v", c)
	}
	if c := colorAt("viridis", 2); c != colorAt("viridis", 1) {
		t.Errorf("clamping")
	}
}
