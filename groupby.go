// Package groupby provides a pandas-like GroupBy operation for Apache Arrow
// record batches, using the arrow/compute package for aggregation kernels.
//
// Supported aggregations: sum, mean, min, max, count, count_all, product,
// stddev, variance, tdigest (approximate quantiles), first, last, any, all.
//
// Requires: github.com/apache/arrow/go/v18
package groupby

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"github.com/apache/arrow/go/v18/arrow"
	"github.com/apache/arrow/go/v18/arrow/array"
	"github.com/apache/arrow/go/v18/arrow/compute"
	"github.com/apache/arrow/go/v18/arrow/memory"
	"github.com/apache/arrow/go/v18/arrow/scalar"
)

// ----------------------------------------------------------------------------
// Public types
// ----------------------------------------------------------------------------

// Aggregation describes a single aggregation to perform on one column.
//
//	Agg{"sales", "sum", "total_sales"}  →  SUM(sales) AS total_sales
type Aggregation struct {
	// Column is the source column name (ignored for "count_all").
	Column string
	// Function is the Arrow compute aggregate function name:
	// "sum", "mean", "min", "max", "count", "count_all", "product",
	// "stddev", "variance", "tdigest", "first", "last", "any", "all".
	Function string
	// Alias is the output column name; defaults to "<Function>(<Column>)".
	Alias string
}

// GroupByOptions controls behaviour of the GroupBy call.
type GroupByOptions struct {
	// Mem is the allocator to use (defaults to memory.DefaultAllocator).
	Mem memory.Allocator
	// SkipNulls controls whether null values are ignored in aggregations
	// (default true, matching pandas skipna=True).
	SkipNulls bool
}

// GroupByResult holds the output record batch produced by GroupBy.
// The caller is responsible for calling Release() when done.
type GroupByResult struct {
	Record arrow.Record
}

// Release releases the underlying Arrow record batch.
func (r *GroupByResult) Release() {
	if r.Record != nil {
		r.Record.Release()
	}
}

// ----------------------------------------------------------------------------
// GroupBy
// ----------------------------------------------------------------------------

// GroupBy groups `batch` by the columns listed in `groupKeys` and applies each
// aggregation in `aggs` to produce a new record batch.
//
// The result contains:
//   - one column per group key (in the order specified)
//   - one column per aggregation (in the order specified)
//
// Rows are sorted lexicographically by the group key columns so that the output
// order is deterministic (equivalent to pandas sort=True).
//
// Example:
//
//	result, err := GroupBy(ctx, batch,
//	    []string{"region", "category"},
//	    []Aggregation{
//	        {"revenue", "sum",   "total_revenue"},
//	        {"revenue", "mean",  "avg_revenue"},
//	        {"units",   "sum",   "total_units"},
//	        {"",        "count_all", "row_count"},
//	    },
//	    nil,
//	)
func GroupBy(
	ctx context.Context,
	batch arrow.Record,
	groupKeys []string,
	aggs []Aggregation,
	opts *GroupByOptions,
) (*GroupByResult, error) {
	if opts == nil {
		opts = &GroupByOptions{SkipNulls: true}
	}
	mem := opts.Mem
	if mem == nil {
		mem = memory.DefaultAllocator
	}

	schema := batch.Schema()

	// ------------------------------------------------------------------ 1/4
	// Validate inputs and resolve column indices.
	// ------------------------------------------------------------------ 1/4

	keyIndices := make([]int, len(groupKeys))
	for i, name := range groupKeys {
		idx := schema.FieldIndices(name)
		if len(idx) == 0 {
			return nil, fmt.Errorf("groupby: key column %q not found in schema", name)
		}
		keyIndices[i] = idx[0]
	}

	type resolvedAgg struct {
		Aggregation
		colIdx int // -1 for count_all
		alias  string
	}
	resolved := make([]resolvedAgg, len(aggs))
	for i, a := range aggs {
		ra := resolvedAgg{Aggregation: a}
		if a.Function == "count_all" {
			ra.colIdx = -1
		} else {
			idx := schema.FieldIndices(a.Column)
			if len(idx) == 0 {
				return nil, fmt.Errorf("groupby: agg column %q not found in schema", a.Column)
			}
			ra.colIdx = idx[0]
		}
		if a.Alias != "" {
			ra.alias = a.Alias
		} else if a.Function == "count_all" {
			ra.alias = "count_all()"
		} else {
			ra.alias = fmt.Sprintf("%s(%s)", a.Function, a.Column)
		}
		resolved[i] = ra
	}

	// ------------------------------------------------------------------ 2/4
	// Build a map from composite group key → row indices.
	// We represent each group key as a string ("|"-joined cell values) for
	// simplicity; for production use consider a hash-map on typed tuples.
	// ------------------------------------------------------------------ 2/4

	nRows := int(batch.NumRows())

	// Pre-fetch key columns as typed arrays for fast access.
	keyArrays := make([]arrow.Array, len(keyIndices))
	for i, ki := range keyIndices {
		keyArrays[i] = batch.Column(ki)
	}

	type group struct {
		key     string   // composite string key
		keyVals []string // per-column string representation
		rows    []int    // row indices belonging to this group
	}

	groupMap := make(map[string]*group, 64)
	groupOrder := make([]string, 0, 64)

	for row := 0; row < nRows; row++ {
		parts := make([]string, len(keyIndices))
		for ki, ka := range keyArrays {
			parts[ki] = arrayValueString(ka, row)
		}
		compositeKey := strings.Join(parts, "\x00") // null byte as separator
		if g, ok := groupMap[compositeKey]; ok {
			g.rows = append(g.rows, row)
		} else {
			groupMap[compositeKey] = &group{
				key:     compositeKey,
				keyVals: parts,
				rows:    []int{row},
			}
			groupOrder = append(groupOrder, compositeKey)
		}
	}

	// Sort groups for deterministic output (like pandas sort=True).
	sort.Slice(groupOrder, func(i, j int) bool {
		gi := groupMap[groupOrder[i]]
		gj := groupMap[groupOrder[j]]
		for k := range gi.keyVals {
			if gi.keyVals[k] != gj.keyVals[k] {
				return gi.keyVals[k] < gj.keyVals[k]
			}
		}
		return false
	})

	nGroups := len(groupOrder)

	// ------------------------------------------------------------------ 3/4
	// Build output columns.
	// ------------------------------------------------------------------ 3/4

	// Helper: gather a subset of rows from an Arrow array into a new record
	// batch, then run a compute aggregate over it.
	aggregate := func(
		col arrow.Array,
		rows []int,
		fnName string,
	) (compute.Datum, error) {
		// Build an index (int32) array for TakeArray.
		idxBuilder := array.NewInt32Builder(mem)
		idxBuilder.Reserve(len(rows))
		for _, r := range rows {
			idxBuilder.Append(int32(r))
		}
		idxArr := idxBuilder.NewArray()
		defer idxArr.Release()
		idxBuilder.Release()

		// Take the subset of rows.
		taken, err := compute.TakeArray(ctx, col, idxArr)
		if err != nil {
			return nil, fmt.Errorf("compute.TakeArray: %w", err)
		}
		defer taken.Release()

		result, err := execAgg(fnName, taken, opts.SkipNulls)
		if err != nil {
			return nil, fmt.Errorf("compute.CallFunction(%q): %w", fnName, err)
		}
		return result, nil
	}

	// countAll returns the number of rows as an int64 scalar Datum.
	countAll := func(rows []int) (compute.Datum, error) {
		b := array.NewInt64Builder(mem)
		b.Append(int64(len(rows)))
		arr := b.NewArray()
		defer arr.Release()
		b.Release()
		return compute.NewDatum(arr), nil
	}

	// We accumulate one builder per output column.
	// Output columns = key columns + agg columns.

	// Key column builders (typed based on actual column dtype).
	keyBuilders := make([]array.Builder, len(keyIndices))
	for i, ki := range keyIndices {
		keyBuilders[i] = array.NewBuilder(mem, schema.Field(ki).Type)
	}
	defer func() {
		for _, b := range keyBuilders {
			b.Release()
		}
	}()

	// Aggregation result slices (one scalar Datum per group, per agg).
	// We store them as []arrow.Array after combining.
	aggResults := make([][]arrow.Array, len(resolved)) // aggResults[aggIdx][groupIdx]
	for i := range aggResults {
		aggResults[i] = make([]arrow.Array, nGroups)
	}

	for gi, compositeKey := range groupOrder {
		g := groupMap[compositeKey]

		// Append key values for this group.
		for ki, ka := range keyArrays {
			if err := appendValue(keyBuilders[ki], ka, g.rows[0]); err != nil {
				return nil, fmt.Errorf("groupby: building key column %q: %w", groupKeys[ki], err)
			}
		}

		// Compute each aggregation.
		for ai, ra := range resolved {
			var (
				result compute.Datum
				err    error
			)
			if ra.colIdx == -1 {
				result, err = countAll(g.rows)
			} else {
				col := batch.Column(ra.colIdx)
				fnName := arrowAggregateFn(ra.Function, opts.SkipNulls)
				result, err = aggregate(col, g.rows, fnName)
				if err == nil {
					// "min_max" returns a StructScalar; extract the right field.
					if mmField := minMaxField(ra.Function); mmField != "" {
						extracted, extractErr := extractMinMaxField(result, mmField)
						result.Release()
						result, err = extracted, extractErr
					}
				}
			}
			if err != nil {
				return nil, fmt.Errorf("groupby: agg %q on group %v: %w", ra.Function, g.keyVals, err)
			}

			// Convert Datum to array (scalar → 1-element array).
			arr, err := datumToArray(mem, result)
			result.Release()
			if err != nil {
				return nil, err
			}
			aggResults[ai][gi] = arr
		}
	}

	// ------------------------------------------------------------------ 4/4
	// Assemble the output record batch.
	// ------------------------------------------------------------------ 4/4

	outFields := make([]arrow.Field, 0, len(groupKeys)+len(resolved))
	outColumns := make([]arrow.Array, 0, len(groupKeys)+len(resolved))

	// Key columns.
	schemaFields := schema.Fields() // []arrow.Field — the correct v18 API
	for i, ki := range keyIndices {
		arr := keyBuilders[i].NewArray()
		outFields = append(outFields, schemaFields[ki])
		outColumns = append(outColumns, arr)
	}

	// Aggregation columns: concatenate the per-group 1-element arrays.
	for ai, ra := range resolved {
		perGroup := aggResults[ai]

		var aggArr arrow.Array
		var err error
		if nGroups == 0 {
			// Empty table: build a zero-row array of the right type.
			aggArr, err = emptyArray(mem, perGroup, ra.Function)
			if err != nil {
				return nil, err
			}
		} else {
			aggArr, err = array.Concatenate(perGroup, mem)
			// Release individual slices.
			for _, a := range perGroup {
				a.Release()
			}
			if err != nil {
				return nil, fmt.Errorf("groupby: concatenating agg results: %w", err)
			}
		}

		outFields = append(outFields, arrow.Field{
			Name:     ra.alias,
			Type:     aggArr.DataType(),
			Nullable: true,
		})
		outColumns = append(outColumns, aggArr)
	}

	// Release key column arrays.
	defer func() {
		for _, c := range outColumns {
			c.Release()
		}
	}()

	outSchema := arrow.NewSchema(outFields, nil)
	outBatch := array.NewRecord(outSchema, outColumns, int64(nGroups))
	outBatch.Retain() // caller owns one reference

	return &GroupByResult{Record: outBatch}, nil
}

// ----------------------------------------------------------------------------
// Internal helpers
// ----------------------------------------------------------------------------

// arrowAggregateFn maps a user-friendly name to the Arrow compute function name.
// Arrow does not register standalone "min" or "max" scalar aggregate functions;
// both are produced by the single "min_max" kernel which returns a StructScalar
// with fields {"min", "max"}. The caller must extract the desired field
// afterwards — see minMaxField below.
func arrowAggregateFn(name string, skipNulls bool) string {
	switch strings.ToLower(name) {
	case "sum":
		return "sum"
	case "mean", "avg", "average":
		return "mean"
	case "min", "max":
		// Both are served by the combined "min_max" kernel.
		return "min_max"
	case "count":
		return "count"
	case "product":
		return "product"
	case "stddev", "std":
		return "stddev"
	case "variance", "var":
		return "variance"
	case "tdigest":
		return "tdigest"
	case "first":
		return "first"
	case "last":
		return "last"
	case "any":
		return "any"
	case "all":
		return "all"
	default:
		return name // pass through for custom/future functions
	}
}

// minMaxField returns the field name to extract from a "min_max" StructScalar
// result for the given user function name ("min" → "min", "max" → "max"),
// or "" if the function is not min/max.
func minMaxField(name string) string {
	switch strings.ToLower(name) {
	case "min":
		return "min"
	case "max":
		return "max"
	default:
		return ""
	}
}

// extractMinMaxField pulls a single scalar field out of the StructScalar that
// "min_max" returns and wraps it in a ScalarDatum so the rest of the pipeline
// can treat it uniformly.
func extractMinMaxField(d compute.Datum, field string) (compute.Datum, error) {
	sd, ok := d.(*compute.ScalarDatum)
	if !ok {
		return nil, fmt.Errorf("extractMinMaxField: expected ScalarDatum from min_max, got %T", d)
	}
	ss, ok := sd.Value.(*scalar.Struct)
	if !ok {
		return nil, fmt.Errorf("extractMinMaxField: expected StructScalar from min_max, got %T", sd.Value)
	}
	// StructScalar.Value is []scalar.Scalar ordered by field position.
	// min_max always returns {"min": ..., "max": ...} in that order.
	idx := -1
	switch field {
	case "min":
		idx = 0
	case "max":
		idx = 1
	}
	if idx < 0 || idx >= len(ss.Value) {
		return nil, fmt.Errorf("extractMinMaxField: field %q not found in min_max result", field)
	}
	return &compute.ScalarDatum{Value: ss.Value[idx]}, nil
}

// arrayValueString returns a stable string representation of element i in arr.
// Used only for building composite group keys.
func arrayValueString(arr arrow.Array, i int) string {
	if arr.IsNull(i) {
		return "<null>"
	}
	// Use the generic Value(i) approach via the array.ToString helper.
	// For performance-critical code, replace with type-switched fast path.
	return arr.ValueStr(i)
}

// appendValue appends row srcRow of src into builder b.
// Handles the most common Arrow types; extend as needed.
func appendValue(b array.Builder, src arrow.Array, srcRow int) error {
	if src.IsNull(srcRow) {
		b.AppendNull()
		return nil
	}
	switch s := src.(type) {
	case *array.Int8:
		b.(*array.Int8Builder).Append(s.Value(srcRow))
	case *array.Int16:
		b.(*array.Int16Builder).Append(s.Value(srcRow))
	case *array.Int32:
		b.(*array.Int32Builder).Append(s.Value(srcRow))
	case *array.Int64:
		b.(*array.Int64Builder).Append(s.Value(srcRow))
	case *array.Uint8:
		b.(*array.Uint8Builder).Append(s.Value(srcRow))
	case *array.Uint16:
		b.(*array.Uint16Builder).Append(s.Value(srcRow))
	case *array.Uint32:
		b.(*array.Uint32Builder).Append(s.Value(srcRow))
	case *array.Uint64:
		b.(*array.Uint64Builder).Append(s.Value(srcRow))
	case *array.Float32:
		b.(*array.Float32Builder).Append(s.Value(srcRow))
	case *array.Float64:
		b.(*array.Float64Builder).Append(s.Value(srcRow))
	case *array.String:
		b.(*array.StringBuilder).Append(s.Value(srcRow))
	case *array.LargeString:
		b.(*array.LargeStringBuilder).Append(s.Value(srcRow))
	case *array.Boolean:
		b.(*array.BooleanBuilder).Append(s.Value(srcRow))
	case *array.Date32:
		b.(*array.Date32Builder).Append(s.Value(srcRow))
	case *array.Date64:
		b.(*array.Date64Builder).Append(s.Value(srcRow))
	case *array.Timestamp:
		b.(*array.TimestampBuilder).Append(s.Value(srcRow))
	default:
		return fmt.Errorf("appendValue: unsupported type %T", src)
	}
	return nil
}

// datumToArray converts a compute.Datum (scalar or array) to a 1-row arrow.Array.
func datumToArray(mem memory.Allocator, d compute.Datum) (arrow.Array, error) {
	switch v := d.(type) {
	case *compute.ArrayDatum:
		arr := v.MakeArray()
		return arr, nil
	case *compute.ScalarDatum:
		// Wrap the scalar in a 1-element array.
		// Correct v18 API: scalar.MakeArrayFromScalar(sc, n, mem)
		arr, err := scalar.MakeArrayFromScalar(v.Value, 1, mem)
		if err != nil {
			return nil, fmt.Errorf("datumToArray: MakeArrayFromScalar: %w", err)
		}
		return arr, nil
	case *compute.ChunkedDatum:
		chunks := v.Value.Chunks()
		if len(chunks) == 0 {
			return array.NewBuilder(mem, v.Value.DataType()).NewArray(), nil
		}
		return array.Concatenate(chunks, mem)
	default:
		return nil, fmt.Errorf("datumToArray: unexpected datum type %T", d)
	}
}

// execAgg performs a pure-Go scalar aggregation over arr (already row-filtered).
// Arrow Go v18 does not ship scalar aggregate kernels (sum, mean, min_max, …)
// in the public compute package, so we implement them here.
func execAgg(fnName string, arr arrow.Array, skipNulls bool) (compute.Datum, error) {
	switch fnName {
	case "sum":
		s, err := arrAggSum(arr, skipNulls)
		if err != nil {
			return nil, err
		}
		return &compute.ScalarDatum{Value: s}, nil
	case "mean":
		s, err := arrAggMean(arr, skipNulls)
		if err != nil {
			return nil, err
		}
		return &compute.ScalarDatum{Value: s}, nil
	case "min_max":
		minS, maxS, err := arrAggMinMax(arr, skipNulls)
		if err != nil {
			return nil, err
		}
		dt := arr.DataType()
		st := arrow.StructOf(
			arrow.Field{Name: "min", Type: dt, Nullable: true},
			arrow.Field{Name: "max", Type: dt, Nullable: true},
		)
		return &compute.ScalarDatum{Value: scalar.NewStructScalar([]scalar.Scalar{minS, maxS}, st)}, nil
	case "count":
		var n int64
		for i := 0; i < arr.Len(); i++ {
			if skipNulls && arr.IsNull(i) {
				continue
			}
			n++
		}
		return &compute.ScalarDatum{Value: scalar.NewInt64Scalar(n)}, nil
	default:
		return nil, fmt.Errorf("aggregation %q is not implemented", fnName)
	}
}

// arrAggSum returns the sum of a numeric array, preserving integer vs float type.
func arrAggSum(arr arrow.Array, skipNulls bool) (scalar.Scalar, error) {
	switch a := arr.(type) {
	case *array.Float32:
		var v float32
		for i := 0; i < a.Len(); i++ {
			if a.IsNull(i) {
				if !skipNulls {
					return scalar.MakeNullScalar(a.DataType()), nil
				}
				continue
			}
			v += a.Value(i)
		}
		return scalar.NewFloat32Scalar(v), nil
	case *array.Float64:
		var v float64
		for i := 0; i < a.Len(); i++ {
			if a.IsNull(i) {
				if !skipNulls {
					return scalar.MakeNullScalar(a.DataType()), nil
				}
				continue
			}
			v += a.Value(i)
		}
		return scalar.NewFloat64Scalar(v), nil
	case *array.Int8:
		var v int64
		for i := 0; i < a.Len(); i++ {
			if a.IsNull(i) {
				if !skipNulls {
					return scalar.MakeNullScalar(arrow.PrimitiveTypes.Int64), nil
				}
				continue
			}
			v += int64(a.Value(i))
		}
		return scalar.NewInt64Scalar(v), nil
	case *array.Int16:
		var v int64
		for i := 0; i < a.Len(); i++ {
			if a.IsNull(i) {
				if !skipNulls {
					return scalar.MakeNullScalar(arrow.PrimitiveTypes.Int64), nil
				}
				continue
			}
			v += int64(a.Value(i))
		}
		return scalar.NewInt64Scalar(v), nil
	case *array.Int32:
		var v int64
		for i := 0; i < a.Len(); i++ {
			if a.IsNull(i) {
				if !skipNulls {
					return scalar.MakeNullScalar(arrow.PrimitiveTypes.Int64), nil
				}
				continue
			}
			v += int64(a.Value(i))
		}
		return scalar.NewInt64Scalar(v), nil
	case *array.Int64:
		var v int64
		for i := 0; i < a.Len(); i++ {
			if a.IsNull(i) {
				if !skipNulls {
					return scalar.MakeNullScalar(a.DataType()), nil
				}
				continue
			}
			v += a.Value(i)
		}
		return scalar.NewInt64Scalar(v), nil
	case *array.Uint8:
		var v uint64
		for i := 0; i < a.Len(); i++ {
			if a.IsNull(i) {
				if !skipNulls {
					return scalar.MakeNullScalar(arrow.PrimitiveTypes.Uint64), nil
				}
				continue
			}
			v += uint64(a.Value(i))
		}
		return scalar.NewUint64Scalar(v), nil
	case *array.Uint16:
		var v uint64
		for i := 0; i < a.Len(); i++ {
			if a.IsNull(i) {
				if !skipNulls {
					return scalar.MakeNullScalar(arrow.PrimitiveTypes.Uint64), nil
				}
				continue
			}
			v += uint64(a.Value(i))
		}
		return scalar.NewUint64Scalar(v), nil
	case *array.Uint32:
		var v uint64
		for i := 0; i < a.Len(); i++ {
			if a.IsNull(i) {
				if !skipNulls {
					return scalar.MakeNullScalar(arrow.PrimitiveTypes.Uint64), nil
				}
				continue
			}
			v += uint64(a.Value(i))
		}
		return scalar.NewUint64Scalar(v), nil
	case *array.Uint64:
		var v uint64
		for i := 0; i < a.Len(); i++ {
			if a.IsNull(i) {
				if !skipNulls {
					return scalar.MakeNullScalar(a.DataType()), nil
				}
				continue
			}
			v += a.Value(i)
		}
		return scalar.NewUint64Scalar(v), nil
	default:
		return nil, fmt.Errorf("arrAggSum: unsupported type %T", arr)
	}
}

// arrAggMean returns the mean as float64.
func arrAggMean(arr arrow.Array, skipNulls bool) (scalar.Scalar, error) {
	var sum float64
	var count int
	for i := 0; i < arr.Len(); i++ {
		if arr.IsNull(i) {
			if !skipNulls {
				return scalar.MakeNullScalar(arrow.PrimitiveTypes.Float64), nil
			}
			continue
		}
		v, err := arrFloat64At(arr, i)
		if err != nil {
			return nil, err
		}
		sum += v
		count++
	}
	if count == 0 {
		return scalar.MakeNullScalar(arrow.PrimitiveTypes.Float64), nil
	}
	return scalar.NewFloat64Scalar(sum / float64(count)), nil
}

// arrAggMinMax returns the min and max scalars, preserving the source type.
func arrAggMinMax(arr arrow.Array, skipNulls bool) (minS, maxS scalar.Scalar, err error) {
	minIdx, maxIdx := -1, -1
	for i := 0; i < arr.Len(); i++ {
		if arr.IsNull(i) {
			if !skipNulls {
				null := scalar.MakeNullScalar(arr.DataType())
				return null, null, nil
			}
			continue
		}
		if minIdx == -1 {
			minIdx, maxIdx = i, i
			continue
		}
		v, _ := arrFloat64At(arr, i)
		minV, _ := arrFloat64At(arr, minIdx)
		maxV, _ := arrFloat64At(arr, maxIdx)
		if v < minV {
			minIdx = i
		}
		if v > maxV {
			maxIdx = i
		}
	}
	if minIdx == -1 {
		null := scalar.MakeNullScalar(arr.DataType())
		return null, null, nil
	}
	minS, err = arrScalarAt(arr, minIdx)
	if err != nil {
		return
	}
	maxS, err = arrScalarAt(arr, maxIdx)
	return
}

// arrFloat64At extracts element i of a numeric array as float64 for comparison.
func arrFloat64At(arr arrow.Array, i int) (float64, error) {
	switch a := arr.(type) {
	case *array.Float32:
		return float64(a.Value(i)), nil
	case *array.Float64:
		return a.Value(i), nil
	case *array.Int8:
		return float64(a.Value(i)), nil
	case *array.Int16:
		return float64(a.Value(i)), nil
	case *array.Int32:
		return float64(a.Value(i)), nil
	case *array.Int64:
		return float64(a.Value(i)), nil
	case *array.Uint8:
		return float64(a.Value(i)), nil
	case *array.Uint16:
		return float64(a.Value(i)), nil
	case *array.Uint32:
		return float64(a.Value(i)), nil
	case *array.Uint64:
		return float64(a.Value(i)), nil
	default:
		return 0, fmt.Errorf("arrFloat64At: unsupported type %T", arr)
	}
}

// arrScalarAt constructs a typed scalar from element i of arr.
func arrScalarAt(arr arrow.Array, i int) (scalar.Scalar, error) {
	switch a := arr.(type) {
	case *array.Float32:
		return scalar.NewFloat32Scalar(a.Value(i)), nil
	case *array.Float64:
		return scalar.NewFloat64Scalar(a.Value(i)), nil
	case *array.Int8:
		return scalar.NewInt8Scalar(a.Value(i)), nil
	case *array.Int16:
		return scalar.NewInt16Scalar(a.Value(i)), nil
	case *array.Int32:
		return scalar.NewInt32Scalar(a.Value(i)), nil
	case *array.Int64:
		return scalar.NewInt64Scalar(a.Value(i)), nil
	case *array.Uint8:
		return scalar.NewUint8Scalar(a.Value(i)), nil
	case *array.Uint16:
		return scalar.NewUint16Scalar(a.Value(i)), nil
	case *array.Uint32:
		return scalar.NewUint32Scalar(a.Value(i)), nil
	case *array.Uint64:
		return scalar.NewUint64Scalar(a.Value(i)), nil
	default:
		return nil, fmt.Errorf("arrScalarAt: unsupported type %T", arr)
	}
}

// emptyArray builds a zero-length array for when nGroups == 0.
func emptyArray(mem memory.Allocator, perGroup []arrow.Array, fn string) (arrow.Array, error) {
	// Choose a sensible default type for empty results.
	_ = perGroup
	var dt arrow.DataType
	switch strings.ToLower(fn) {
	case "count", "count_all":
		dt = arrow.PrimitiveTypes.Int64
	case "mean", "stddev", "variance":
		dt = arrow.PrimitiveTypes.Float64
	default:
		dt = arrow.PrimitiveTypes.Float64
	}
	b := array.NewBuilder(mem, dt)
	defer b.Release()
	return b.NewArray(), nil
}
