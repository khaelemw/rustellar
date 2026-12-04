import SBLS.SparseBLS;
import BLS_Results.SBLS_Results;
import java.nio.file.*;
import java.util.*;

/** Runs SparseBLS on a CSV of time,value,error (value: larger is fainter).
 *  Writes frequency,period,sr to OUT and prints the search time, best of
 *  REPEATS runs after one warm-up. Usage: RunSbls IN OUT REPEATS */
public class RunSbls {
    public static void main(String[] a) throws Exception {
        List<String> lines = Files.readAllLines(Paths.get(a[0]));
        int n = lines.size();
        double[] t = new double[n], v = new double[n], e = new double[n];
        for (int i = 0; i < n; i++) {
            String[] f = lines.get(i).split(",");
            t[i] = Double.parseDouble(f[0]); v[i] = Double.parseDouble(f[1]); e[i] = Double.parseDouble(f[2]);
        }
        int repeats = Integer.parseInt(a[2]);
        SBLS_Results r = SparseBLS.SparseBLSmethod(t, v, e); // warm-up
        long best = Long.MAX_VALUE;
        for (int k = 0; k < repeats; k++) {
            long s = System.nanoTime();
            r = SparseBLS.SparseBLSmethod(t, v, e);
            best = Math.min(best, System.nanoTime() - s);
        }
        StringBuilder sb = new StringBuilder("frequency,sr\n");
        double[] fr = r.getFrequencies(), p = r.getPowers();
        for (int i = 0; i < fr.length; i++) sb.append(Double.toString(fr[i])).append(',').append(Double.toString(p[i])).append('\n');
        Files.writeString(Paths.get(a[1]), sb.toString());
        System.out.println("points " + n + " frequencies " + fr.length + " seconds " + best / 1e9);
    }
}
