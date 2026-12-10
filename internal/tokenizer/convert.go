package tokenizer

import (
	"fmt"
	"math"
	"reflect"
)

const maxInt = int(^uint(0) >> 1)

// GGUF metadata arrives as `any`: the concrete value depends on the writer's
// array type ([]string, []any, []int32, []float64, ...). These helpers accept
// any *slice or array of numeric/string values*, but cap the element count
// before allocating and reject mixed/non-scalar arrays explicitly instead of
// coercing garbage into a vocabulary.
func derefValue(v reflect.Value) reflect.Value {
	for v.IsValid() && (v.Kind() == reflect.Interface || v.Kind() == reflect.Ptr) {
		if v.IsNil() {
			return reflect.Value{}
		}
		v = v.Elem()
	}
	return v
}

func sliceValue(v any, key string) (reflect.Value, error) {
	rv := derefValue(reflect.ValueOf(v))
	if !rv.IsValid() || (rv.Kind() != reflect.Slice && rv.Kind() != reflect.Array) {
		return reflect.Value{}, fmt.Errorf("%w: %s is not a slice", errInvalid, key)
	}
	if rv.Len() > maxVocab {
		return reflect.Value{}, fmt.Errorf("%w: %s has %d elements (cap %d)", errLimit, key, rv.Len(), maxVocab)
	}
	return rv, nil
}

func stringSlice(v any, key string) ([]string, error) {
	rv, err := sliceValue(v, key)
	if err != nil {
		return nil, err
	}
	out := make([]string, rv.Len())
	for i := range out {
		e := derefValue(rv.Index(i))
		if !e.IsValid() || e.Kind() != reflect.String {
			return nil, fmt.Errorf("%w: %s[%d] is not a string", errInvalid, key, i)
		}
		out[i] = e.String()
	}
	return out, nil
}

func numericValue(v reflect.Value) (float64, bool) {
	if !v.IsValid() {
		return 0, false
	}
	switch v.Kind() {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return float64(v.Int()), true
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		return float64(v.Uint()), true
	case reflect.Float32, reflect.Float64:
		return v.Float(), true
	}
	return 0, false
}

func float32Slice(v any, key string) ([]float32, error) {
	rv, err := sliceValue(v, key)
	if err != nil {
		return nil, err
	}
	out := make([]float32, rv.Len())
	for i := range out {
		f, ok := numericValue(derefValue(rv.Index(i)))
		if !ok || math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("%w: %s[%d] is not a finite number", errInvalid, key, i)
		}
		out[i] = float32(f)
	}
	return out, nil
}

func intSlice(v any, key string) ([]int, error) {
	rv, err := sliceValue(v, key)
	if err != nil {
		return nil, err
	}
	out := make([]int, rv.Len())
	for i := range out {
		e := derefValue(rv.Index(i))
		if !e.IsValid() {
			return nil, fmt.Errorf("%w: %s[%d] is nil", errInvalid, key, i)
		}
		switch e.Kind() {
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
			n := e.Int()
			if n < 0 || n > int64(maxInt) {
				return nil, fmt.Errorf("%w: %s[%d]=%d out of range", errInvalid, key, i, n)
			}
			out[i] = int(n)
		case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
			n := e.Uint()
			if n > uint64(maxInt) {
				return nil, fmt.Errorf("%w: %s[%d]=%d out of range", errInvalid, key, i, n)
			}
			out[i] = int(n)
		default:
			return nil, fmt.Errorf("%w: %s[%d] is not an integer", errInvalid, key, i)
		}
	}
	return out, nil
}
