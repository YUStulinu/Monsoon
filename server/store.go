package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
)

// Field is one variable of one dataset on a regular latitude-longitude grid.
type Field struct {
	ID      string    `json:"id"`
	Dataset string    `json:"dataset"`
	Name    string    `json:"name"`
	Units   string    `json:"units"`
	File    string    `json:"file"`
	NLat    int       `json:"nlat"`
	NLon    int       `json:"nlon"`
	LeadsH  []int     `json:"leads_h"`
	Start   string    `json:"start"`
	Min     float64   `json:"min"`
	Max     float64   `json:"max"`
	Palette string    `json:"palette"`
	Lat0    float64   `json:"lat0"` // latitude of the first row
	DLat    float64   `json:"dlat"`
	data    []float32 // [lead][lat][lon]
}

// Store holds every field in memory, plus the land-sea mask for coastlines.
type Store struct {
	Fields map[string]*Field
	Order  []string
	Land   *Field
}

// LoadStore reads catalog.json and the files it names.
func LoadStore(dir string) (*Store, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "catalog.json"))
	if err != nil {
		return nil, err
	}
	var cat struct {
		Fields []*Field `json:"fields"`
		Land   *Field   `json:"land"`
	}
	if err := json.Unmarshal(raw, &cat); err != nil {
		return nil, fmt.Errorf("catalog.json: %w", err)
	}
	s := &Store{Fields: map[string]*Field{}}
	load := func(f *Field, nlead int) error {
		b, err := os.ReadFile(filepath.Join(dir, f.File))
		if err != nil {
			return err
		}
		want := nlead * f.NLat * f.NLon
		if len(b) != 4*want {
			return fmt.Errorf("%s: %d bytes, expected %d", f.File, len(b), 4*want)
		}
		f.data = make([]float32, want)
		for i := range f.data {
			f.data[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
		}
		return nil
	}
	for _, f := range cat.Fields {
		if err := load(f, len(f.LeadsH)); err != nil {
			return nil, err
		}
		s.Fields[f.ID] = f
		s.Order = append(s.Order, f.ID)
	}
	if cat.Land != nil {
		if err := load(cat.Land, 1); err != nil {
			return nil, err
		}
		s.Land = cat.Land
	}
	return s, nil
}

// Value is the bilinear value at (lat, lon) in degrees for lead index k.
// Longitude wraps; latitude is clamped to the grid.
func (f *Field) Value(k int, lat, lon float64) float64 {
	y := (lat - f.Lat0) / f.DLat
	y = math.Max(0, math.Min(float64(f.NLat-1), y))
	x := math.Mod(lon, 360)
	if x < 0 {
		x += 360
	}
	x = x / (360 / float64(f.NLon))
	j0 := int(math.Floor(y))
	if j0 >= f.NLat-1 {
		j0 = f.NLat - 2
	}
	i0 := int(math.Floor(x)) % f.NLon
	i1 := (i0 + 1) % f.NLon
	wy, wx := y-float64(j0), x-math.Floor(x)
	base := k * f.NLat * f.NLon
	at := func(j, i int) float64 { return float64(f.data[base+j*f.NLon+i]) }
	return (1-wy)*((1-wx)*at(j0, i0)+wx*at(j0, i1)) + wy*((1-wx)*at(j0+1, i0)+wx*at(j0+1, i1))
}
