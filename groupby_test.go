package groupby

import (
	"context"
	"fmt"
	"testing"

	"github.com/apache/arrow/go/v18/arrow"
	"github.com/apache/arrow/go/v18/arrow/array"
	"github.com/apache/arrow/go/v18/arrow/memory"
)

// ─────────────────────────────────────────────────────────────────────────────
// Helper: build a record batch from raw slices
// ─────────────────────────────────────────────────────────────────────────────

func makeRecord(mem memory.Allocator) arrow.Record {
	// Schema:  region(string)  category(string)  revenue(float64)  units(int64)
	schema := arrow.NewSchema([]arrow.Field{
		{Name: "region", Type: arrow.BinaryTypes.String},
		{Name: "category", Type: arrow.BinaryTypes.String},
		{Name: "revenue", Type: arrow.PrimitiveTypes.Float64},
		{Name: "units", Type: arrow.PrimitiveTypes.Int64},
	}, nil)

	regions := []string{"EU", "US", "EU", "US", "EU", "US"}
	categories := []string{"A", "A", "B", "B", "A", "A"}
	revenues := []float64{100, 200, 150, 300, 50, 250}
	units := []int64{10, 20, 15, 30, 5, 25}

	rb := array.NewStringBuilder(mem)
	defer rb.Release()
	rb.AppendValues(regions, nil)
	regionArr := rb.NewArray()

	cb := array.NewStringBuilder(mem)
	defer cb.Release()
	cb.AppendValues(categories, nil)
	catArr := cb.NewArray()

	revB := array.NewFloat64Builder(mem)
	defer revB.Release()
	revB.AppendValues(revenues, nil)
	revArr := revB.NewArray()

	unitsB := array.NewInt64Builder(mem)
	defer unitsB.Release()
	unitsB.AppendValues(units, nil)
	unitsArr := unitsB.NewArray()

	rec := array.NewRecord(schema, []arrow.Array{regionArr, catArr, revArr, unitsArr}, int64(len(regions)))
	regionArr.Release()
	catArr.Release()
	revArr.Release()
	unitsArr.Release()
	return rec
}

// ─────────────────────────────────────────────────────────────────────────────
// Example
// ─────────────────────────────────────────────────────────────────────────────

func ExampleGroupBy() {
	mem := memory.NewGoAllocator()
	ctx := context.Background()

	batch := makeRecord(mem)
	defer batch.Release()

	result, err := GroupBy(ctx, batch,
		[]string{"region", "category"},
		[]Aggregation{
			{Column: "revenue", Function: "sum", Alias: "total_revenue"},
			{Column: "revenue", Function: "mean", Alias: "avg_revenue"},
			{Column: "units", Function: "sum", Alias: "total_units"},
			{Function: "count_all", Alias: "n_rows"},
		},
		nil,
	)
	if err != nil {
		panic(err)
	}
	defer result.Release()

	fmt.Println("Schema:", result.Record.Schema())
	fmt.Println("Rows:  ", result.Record.NumRows())

	// Output:
	// Schema: schema:
	//   fields: 6
	//     - region: type=utf8
	//     - category: type=utf8
	//     - total_revenue: type=float64, nullable
	//     - avg_revenue: type=float64, nullable
	//     - total_units: type=int64, nullable
	//     - n_rows: type=int64, nullable
	// Rows:   4
}

// ─────────────────────────────────────────────────────────────────────────────
// Unit tests
// ─────────────────────────────────────────────────────────────────────────────

func TestGroupBy_Sum(t *testing.T) {
	mem := memory.NewGoAllocator()
	ctx := context.Background()

	batch := makeRecord(mem)
	defer batch.Release()

	res, err := GroupBy(ctx, batch,
		[]string{"region"},
		[]Aggregation{
			{Column: "revenue", Function: "sum", Alias: "rev_sum"},
		},
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Release()

	// EU:  100+150+50 = 300
	// US:  200+300+250 = 750
	// Sorted: EU first, then US.
	rec := res.Record
	if rec.NumRows() != 2 {
		t.Fatalf("expected 2 groups, got %d", rec.NumRows())
	}

	revSumCol := rec.Column(1).(*array.Float64)
	got := map[string]float64{}
	regionCol := rec.Column(0).(*array.String)
	for i := 0; i < int(rec.NumRows()); i++ {
		got[regionCol.Value(i)] = revSumCol.Value(i)
	}
	if got["EU"] != 300 {
		t.Errorf("EU sum: want 300, got %v", got["EU"])
	}
	if got["US"] != 750 {
		t.Errorf("US sum: want 750, got %v", got["US"])
	}
}

func TestGroupBy_MultiKey(t *testing.T) {
	mem := memory.NewGoAllocator()
	ctx := context.Background()

	batch := makeRecord(mem)
	defer batch.Release()

	res, err := GroupBy(ctx, batch,
		[]string{"region", "category"},
		[]Aggregation{
			{Column: "revenue", Function: "sum", Alias: "rev_sum"},
			{Function: "count_all", Alias: "cnt"},
		},
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Release()

	// (EU,A): 100+50=150  n=2
	// (EU,B): 150         n=1
	// (US,A): 200+250=450 n=2
	// (US,B): 300         n=1
	if res.Record.NumRows() != 4 {
		t.Fatalf("expected 4 groups, got %d", res.Record.NumRows())
	}
}

func TestGroupBy_CountAll(t *testing.T) {
	mem := memory.NewGoAllocator()
	ctx := context.Background()

	batch := makeRecord(mem)
	defer batch.Release()

	res, err := GroupBy(ctx, batch,
		[]string{"region"},
		[]Aggregation{
			{Function: "count_all", Alias: "n"},
		},
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Release()

	rec := res.Record
	nCol := rec.Column(1).(*array.Int64)
	regionCol := rec.Column(0).(*array.String)
	counts := map[string]int64{}
	for i := 0; i < int(rec.NumRows()); i++ {
		counts[regionCol.Value(i)] = nCol.Value(i)
	}
	if counts["EU"] != 3 {
		t.Errorf("EU count: want 3, got %d", counts["EU"])
	}
	if counts["US"] != 3 {
		t.Errorf("US count: want 3, got %d", counts["US"])
	}
}

func TestGroupBy_EmptyBatch(t *testing.T) {
	mem := memory.NewGoAllocator()
	ctx := context.Background()

	schema := arrow.NewSchema([]arrow.Field{
		{Name: "region", Type: arrow.BinaryTypes.String},
		{Name: "revenue", Type: arrow.PrimitiveTypes.Float64},
	}, nil)
	regionArr := array.NewStringBuilder(mem).NewArray()
	revArr := array.NewFloat64Builder(mem).NewArray()
	defer regionArr.Release()
	defer revArr.Release()
	batch := array.NewRecord(schema, []arrow.Array{regionArr, revArr}, 0)
	defer batch.Release()

	res, err := GroupBy(ctx, batch,
		[]string{"region"},
		[]Aggregation{{Column: "revenue", Function: "sum", Alias: "rev_sum"}},
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Release()

	if res.Record.NumRows() != 0 {
		t.Errorf("expected 0 rows for empty input, got %d", res.Record.NumRows())
	}
}

func TestGroupBy_UnknownColumn(t *testing.T) {
	mem := memory.NewGoAllocator()
	ctx := context.Background()

	batch := makeRecord(mem)
	defer batch.Release()

	_, err := GroupBy(ctx, batch,
		[]string{"nonexistent"},
		[]Aggregation{{Column: "revenue", Function: "sum"}},
		nil,
	)
	if err == nil {
		t.Error("expected error for unknown key column, got nil")
	}
}

func BenchmarkGroupBy_MultiKey(b *testing.B) {
	mem := memory.NewGoAllocator()
	ctx := context.Background()

	batch := makeRecord(mem)
	defer batch.Release()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		res, err := GroupBy(ctx, batch,
			[]string{"region", "category"},
			[]Aggregation{
				{Column: "revenue", Function: "sum", Alias: "rev_sum"},
				{Function: "count_all", Alias: "cnt"},
			},
			nil,
		)
		if err != nil {
			b.Fatal(err)
		}
		res.Release()
	}
}

func TestGroupBy_Min_Max(t *testing.T) {
	mem := memory.NewGoAllocator()
	ctx := context.Background()

	batch := makeRecord(mem)
	defer batch.Release()

	res, err := GroupBy(ctx, batch,
		[]string{"region"},
		[]Aggregation{
			{Column: "revenue", Function: "min", Alias: "min_rev"},
			{Column: "revenue", Function: "max", Alias: "max_rev"},
		},
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Release()

	rec := res.Record
	regionCol := rec.Column(0).(*array.String)
	minCol := rec.Column(1).(*array.Float64)
	maxCol := rec.Column(2).(*array.Float64)

	for i := 0; i < int(rec.NumRows()); i++ {
		r := regionCol.Value(i)
		switch r {
		case "EU":
			if minCol.Value(i) != 50 || maxCol.Value(i) != 150 {
				t.Errorf("EU min/max: got %v/%v", minCol.Value(i), maxCol.Value(i))
			}
		case "US":
			if minCol.Value(i) != 200 || maxCol.Value(i) != 300 {
				t.Errorf("US min/max: got %v/%v", minCol.Value(i), maxCol.Value(i))
			}
		}
	}
}
