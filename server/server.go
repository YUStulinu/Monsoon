package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync"
)

// Server routes:
//
//	GET /api/catalog                         the fields (without data)
//	GET /api/value?field=&lead=&lat=&lon=    {"value": ...}
//	GET /tiles/{field}/{lead}/{z}/{x}/{y}.png
//	GET /...                                 the globe's static files
type Server struct {
	store *Store
	mux   *http.ServeMux
	mu    sync.Mutex
	cache map[string][]byte
	order []string
}

const cacheTiles = 4096

func NewServer(store *Store, web string) *Server {
	s := &Server{store: store, mux: http.NewServeMux(), cache: map[string][]byte{}}
	s.mux.HandleFunc("GET /api/catalog", s.catalog)
	s.mux.HandleFunc("GET /api/value", s.value)
	s.mux.HandleFunc("GET /tiles/{field}/{lead}/{z}/{x}/{y}", s.tile)
	if web != "" {
		s.mux.Handle("GET /", http.FileServer(http.Dir(web)))
	}
	return s
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Access-Control-Allow-Origin", "*")
	s.mux.ServeHTTP(w, r)
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(v)
}

func (s *Server) catalog(w http.ResponseWriter, r *http.Request) {
	out := make([]*Field, 0, len(s.store.Order))
	for _, id := range s.store.Order {
		out = append(out, s.store.Fields[id])
	}
	writeJSON(w, map[string]any{"fields": out})
}

func (s *Server) field(w http.ResponseWriter, id, lead string) (*Field, int, bool) {
	f, ok := s.store.Fields[id]
	if !ok {
		http.Error(w, "unknown field", http.StatusNotFound)
		return nil, 0, false
	}
	k, err := strconv.Atoi(lead)
	if err != nil || k < 0 || k >= len(f.LeadsH) {
		http.Error(w, "lead out of range", http.StatusBadRequest)
		return nil, 0, false
	}
	return f, k, true
}

func (s *Server) value(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	f, k, ok := s.field(w, q.Get("field"), q.Get("lead"))
	if !ok {
		return
	}
	lat, e1 := strconv.ParseFloat(q.Get("lat"), 64)
	lon, e2 := strconv.ParseFloat(q.Get("lon"), 64)
	if e1 != nil || e2 != nil || lat < -90 || lat > 90 {
		http.Error(w, "bad lat/lon", http.StatusBadRequest)
		return
	}
	writeJSON(w, map[string]any{"value": f.Value(k, lat, lon), "units": f.Units})
}

func (s *Server) tile(w http.ResponseWriter, r *http.Request) {
	f, k, ok := s.field(w, r.PathValue("field"), r.PathValue("lead"))
	if !ok {
		return
	}
	z, e1 := strconv.Atoi(r.PathValue("z"))
	x, e2 := strconv.Atoi(r.PathValue("x"))
	y, e3 := strconv.Atoi(strings.TrimSuffix(r.PathValue("y"), ".png"))
	if e1 != nil || e2 != nil || e3 != nil || z < 0 || z > 8 || x < 0 || y < 0 || x >= 1<<z || y >= 1<<z {
		http.Error(w, "bad tile", http.StatusBadRequest)
		return
	}
	key := fmt.Sprintf("%s/%d/%d/%d/%d", f.ID, k, z, x, y)
	s.mu.Lock()
	png, hit := s.cache[key]
	s.mu.Unlock()
	if !hit {
		png = RenderTile(f, s.store.Land, k, z, x, y)
		s.mu.Lock()
		if len(s.order) >= cacheTiles {
			delete(s.cache, s.order[0])
			s.order = s.order[1:]
		}
		s.cache[key] = png
		s.order = append(s.order, key)
		s.mu.Unlock()
	}
	w.Header().Set("Content-Type", "image/png")
	w.Header().Set("Cache-Control", "public, max-age=3600")
	w.Write(png)
}
